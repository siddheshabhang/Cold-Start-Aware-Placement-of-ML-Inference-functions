package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"time"
)

// PlacementMode controls how the gateway selects between WASM and OCI pools.
type PlacementMode string

const (
	ModeAllWASM      PlacementMode = "all-wasm"
	ModeAllContainer PlacementMode = "all-container"
	ModeHybrid       PlacementMode = "hybrid"
)

// RouterConfig holds placement policy thresholds.
type RouterConfig struct {
	Mode          PlacementMode
	MemPressureMB float64 // Total worker RSS above which new OCI spawns are blocked
	PrewarmRate   float64 // Minimum req/s in hybrid mode to trigger async OCI prewarm
	AsyncPrewarm  bool
	ReqTimeout    time.Duration
}

// Router orchestrates spike-aware placement, execution, and CSV logging.
type Router struct {
	cfg      RouterConfig
	ewma     *EWMADetector
	wasmPool *WorkerPool
	ociPool  *WorkerPool
	logger   *CSVLogger
}

// HTTPInferResponse is returned by POST /infer.
type HTTPInferResponse struct {
	ClassID        int         `json:"class_id"`
	Label          string      `json:"label"`
	Confidence     float64     `json:"confidence"`
	InferenceMs    float64     `json:"inference_ms"`
	TotalLatencyMs float64     `json:"total_latency_ms"`
	RuntimeUsed    RuntimeKind `json:"runtime_used"`
	IsColdStart    bool        `json:"is_cold_start"`
	WorkerRSSMB    float64     `json:"worker_rss_mb"`
	Mode           string      `json:"mode"`
	SpikeDetected  bool        `json:"spike_detected"`
}

func NewRouter(cfg RouterConfig, ewma *EWMADetector, wasmPool, ociPool *WorkerPool, logger *CSVLogger) *Router {
	return &Router{
		cfg:      cfg,
		ewma:     ewma,
		wasmPool: wasmPool,
		ociPool:  ociPool,
		logger:   logger,
	}
}

// selectWorker implements the placement policy for all 3 modes.
func (r *Router) selectWorker(ctx context.Context, stats EWMAStats) (*Worker, *WorkerPool, bool, error) {
	switch r.cfg.Mode {
	case ModeAllWASM:
		w, cold, err := r.wasmPool.AcquireOrSpawn(ctx)
		return w, r.wasmPool, cold, err

	case ModeAllContainer:
		w, cold, err := r.ociPool.AcquireOrSpawn(ctx)
		return w, r.ociPool, cold, err

	case ModeHybrid:
		wasmStats := r.wasmPool.Stats()
		ociStats := r.ociPool.Stats()
		totalRSS := wasmStats.TotalRSSMB + ociStats.TotalRSSMB
		highMemPressure := r.cfg.MemPressureMB > 0 && totalRSS >= r.cfg.MemPressureMB

		// 1. Fast path: if a warm OCI container is immediately idle and memory is healthy,
		//    use it for ~3.7x faster steady-state inference with zero cold-start penalty.
		if !highMemPressure {
			if w := r.ociPool.TryAcquireWarm(); w != nil {
				return w, r.ociPool, false, nil
			}
		}

		// 2. Cold-start risk / spike / memory-pressure path:
		//    When a spike hits, memory is tight, or no warm OCI exists yet,
		//    immediately serve via WASM (~200-350ms cold start vs ~4.6s OCI).
		if stats.IsSpike || highMemPressure || r.ociPool.ActiveOrSpawning() == 0 {
			// If traffic is sustained (or starting to build) and memory allows,
			// asynchronously warm 1 OCI instance in the background so subsequent
			// steady requests graduate to fast native OCI inference without blocking.
			if r.cfg.AsyncPrewarm && !highMemPressure &&
				r.ociPool.ActiveOrSpawning() == 0 &&
				stats.InstRate >= r.cfg.PrewarmRate {
				r.ociPool.PrewarmAsync()
			}
			w, cold, err := r.wasmPool.AcquireOrSpawn(ctx)
			return w, r.wasmPool, cold, err
		}

		// 3. Steady-state overflow path (OCI already active/warming, no spike, memory OK):
		//    Try an idle warm WASM worker first to avoid blocking; otherwise acquire/spawn OCI.
		if w := r.wasmPool.TryAcquireWarm(); w != nil {
			return w, r.wasmPool, false, nil
		}
		if r.ociPool.CanSpawn() {
			w, cold, err := r.ociPool.AcquireOrSpawn(ctx)
			return w, r.ociPool, cold, err
		}
		// Both pools busy; wait on WASM if it has spawn headroom, else wait on OCI.
		if r.wasmPool.CanSpawn() {
			w, cold, err := r.wasmPool.AcquireOrSpawn(ctx)
			return w, r.wasmPool, cold, err
		}
		w, cold, err := r.ociPool.AcquireOrSpawn(ctx)
		return w, r.ociPool, cold, err

	default:
		return nil, nil, false, fmt.Errorf("unknown placement mode: %s", r.cfg.Mode)
	}
}

// HandleInfer handles POST /infer.
func (r *Router) HandleInfer(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed; use POST"}`, http.StatusMethodNotAllowed)
		return
	}

	arrival := time.Now()
	body, err := io.ReadAll(io.LimitReader(req.Body, 4<<20)) // 4 MB max
	if err != nil {
		http.Error(w, `{"error":"failed to read request body"}`, http.StatusBadRequest)
		return
	}
	if len(body) == 0 {
		body = []byte(`{"mock":true}`)
	}

	ewmaStats := r.ewma.RecordArrival(arrival)

	ctx, cancel := context.WithTimeout(req.Context(), r.cfg.ReqTimeout)
	defer cancel()

	worker, pool, isCold, err := r.selectWorker(ctx, ewmaStats)
	if err != nil {
		log.Printf("[router] worker acquisition failed (mode=%s): %v", r.cfg.Mode, err)
		http.Error(w, fmt.Sprintf(`{"error":%q}`, err.Error()), http.StatusServiceUnavailable)
		return
	}

	workerResp, inferErr := worker.Infer(body)
	totalLatencyMs := float64(time.Since(arrival).Microseconds()) / 1000.0

	if inferErr != nil {
		pool.Release(worker, true)
		log.Printf("[router] inference failed on %s: %v", worker.ID, inferErr)
		http.Error(w, fmt.Sprintf(`{"error":%q}`, inferErr.Error()), http.StatusInternalServerError)
		return
	}

	// Capture RSS outside the latency measurement window.
	rssMB := pool.FallbackRSSMB(worker)
	pool.Release(worker, false)

	// Persist per-request metrics row to CSV.
	if r.logger != nil {
		if logErr := r.logger.Log(MetricRecord{
			Timestamp:          arrival,
			Mode:               string(r.cfg.Mode),
			RuntimeUsed:        string(worker.Runtime),
			IsColdStart:        isCold,
			TotalLatencyMs:     totalLatencyMs,
			InferenceLatencyMs: workerResp.InferenceMs,
			WorkerRSSMB:        rssMB,
		}); logErr != nil {
			log.Printf("[metrics] CSV write error: %v", logErr)
		}
	}

	out := HTTPInferResponse{
		ClassID:        workerResp.ClassID,
		Label:          workerResp.Label,
		Confidence:     workerResp.Confidence,
		InferenceMs:    workerResp.InferenceMs,
		TotalLatencyMs: totalLatencyMs,
		RuntimeUsed:    worker.Runtime,
		IsColdStart:    isCold,
		WorkerRSSMB:    rssMB,
		Mode:           string(r.cfg.Mode),
		SpikeDetected:  ewmaStats.IsSpike,
	}

	log.Printf("[req] mode=%s runtime=%-9s cold=%-5v total=%7.1fms infer=%6.1fms rss=%5.1fMB spike=%-5v rate=%.1f/%.1f",
		r.cfg.Mode, worker.Runtime, isCold, totalLatencyMs, workerResp.InferenceMs, rssMB,
		ewmaStats.IsSpike, ewmaStats.InstRate, ewmaStats.EWMARate)

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(out)
}

// HandleHealth handles GET /health for live monitoring and readiness checks.
func (r *Router) HandleHealth(w http.ResponseWriter, req *http.Request) {
	wasmStats := r.wasmPool.Stats()
	ociStats := r.ociPool.Stats()
	resp := map[string]any{
		"status":           "ok",
		"mode":             r.cfg.Mode,
		"ewma":             r.ewma.Stats(),
		"wasm_pool":        wasmStats,
		"oci_pool":         ociStats,
		"total_worker_rss": wasmStats.TotalRSSMB + ociStats.TotalRSSMB,
		"mem_pressure_mb":  r.cfg.MemPressureMB,
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

// HandleReset handles POST /admin/reset to force immediate scale-to-zero and clear EWMA.
func (r *Router) HandleReset(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		http.Error(w, `{"error":"use POST"}`, http.StatusMethodNotAllowed)
		return
	}
	evictedWASM := r.wasmPool.ScaleToZeroNow()
	evictedOCI := r.ociPool.ScaleToZeroNow()
	r.ewma.Reset()
	log.Printf("[admin] Reset complete: evicted wasm=%d oci=%d", evictedWASM, evictedOCI)

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":       "reset",
		"evicted_wasm": evictedWASM,
		"evicted_oci":  evictedOCI,
	})
}
