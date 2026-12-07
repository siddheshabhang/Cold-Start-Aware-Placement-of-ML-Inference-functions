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
	ModeAllWASM           PlacementMode = "all-wasm"
	ModeAllContainer      PlacementMode = "all-container"
	ModeKeepWarmContainer PlacementMode = "keep-warm-container"
	ModeHybridNoEWMA      PlacementMode = "hybrid-no-ewma"
	ModeHybridEWMA        PlacementMode = "hybrid-ewma"
	ModeHybrid            PlacementMode = "hybrid" // alias for hybrid-ewma
)

// RouterConfig holds placement policy thresholds.
type RouterConfig struct {
	Mode          PlacementMode
	MemBudgetMB   float64 // Hard total worker RSS budget; triggers LRU eviction of idle workers
	MemPressureMB float64 // Total worker RSS above which new OCI spawns are suppressed
	PrewarmRate   float64 // Minimum req/s in hybrid-ewma mode to trigger async OCI prewarm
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
	LiveWorkers    int         `json:"live_workers"`
	BusyWorkers    int         `json:"busy_workers"`
	TotalPoolRSSMB float64     `json:"total_pool_rss_mb"`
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

// enforceMemBudget LRU-evicts idle workers if total RSS across pools exceeds MemBudgetMB.
func (r *Router) enforceMemBudget(expectedAddMB float64) {
	if r.cfg.MemBudgetMB <= 0 {
		return
	}
	for i := 0; i < 8; i++ {
		total := r.wasmPool.Stats().TotalRSSMB + r.ociPool.Stats().TotalRSSMB
		if total+expectedAddMB <= r.cfg.MemBudgetMB {
			return
		}
		// Prefer evicting heavier idle WASM workers first, then idle OCI workers.
		if !r.wasmPool.EvictOldestIdle() {
			if !r.ociPool.EvictOldestIdle() {
				return
			}
		}
	}
}

// selectWorker implements the placement policy for all 5 modes.
func (r *Router) selectWorker(ctx context.Context, fnID string, stats EWMAStats) (*Worker, *WorkerPool, bool, error) {
	switch r.cfg.Mode {
	case ModeAllWASM:
		if w := r.wasmPool.TryAcquireWarm(fnID); w != nil {
			return w, r.wasmPool, false, nil
		}
		r.enforceMemBudget(74.0)
		w, cold, err := r.wasmPool.AcquireOrSpawn(ctx, fnID)
		return w, r.wasmPool, cold, err

	case ModeAllContainer, ModeKeepWarmContainer:
		if w := r.ociPool.TryAcquireWarm(fnID); w != nil {
			return w, r.ociPool, false, nil
		}
		r.enforceMemBudget(r.ociPool.EstimatedWorkerMB())
		w, cold, err := r.ociPool.AcquireOrSpawn(ctx, fnID)
		return w, r.ociPool, cold, err

	case ModeHybridNoEWMA:
		// Ablation baseline (no EWMA spike detector):
		//   1. Warm OCI for fnID if immediately free
		//   2. Warm WASM for fnID if immediately free
		//   3. Cold-start WASM immediately AND unconditionally async-prewarm OCI for fnID
		if w := r.ociPool.TryAcquireWarm(fnID); w != nil {
			return w, r.ociPool, false, nil
		}
		if w := r.wasmPool.TryAcquireWarm(fnID); w != nil {
			return w, r.wasmPool, false, nil
		}
		if r.cfg.AsyncPrewarm && r.ociPool.ActiveOrSpawningFor(fnID) == 0 {
			r.enforceMemBudget(r.ociPool.EstimatedWorkerMB())
			r.ociPool.PrewarmAsync(fnID)
		}
		r.enforceMemBudget(r.wasmPool.EstimatedWorkerMB())
		w, cold, err := r.wasmPool.AcquireOrSpawn(ctx, fnID)
		return w, r.wasmPool, cold, err

	case ModeHybridEWMA, ModeHybrid:
		wasmStats := r.wasmPool.Stats()
		ociStats := r.ociPool.Stats()
		totalRSS := wasmStats.TotalRSSMB + ociStats.TotalRSSMB
		highMemPressure := r.cfg.MemPressureMB > 0 && totalRSS >= r.cfg.MemPressureMB

		// 1. Fast path: warm OCI container for fnID.
		if !highMemPressure {
			if w := r.ociPool.TryAcquireWarm(fnID); w != nil {
				return w, r.ociPool, false, nil
			}
		}

		// 2. Cold-start / spike / memory-pressure path:
		if stats.IsSpike || highMemPressure || r.ociPool.ActiveOrSpawningFor(fnID) == 0 {
			if r.cfg.AsyncPrewarm && !highMemPressure &&
				r.ociPool.ActiveOrSpawningFor(fnID) == 0 &&
				stats.InstRate >= r.cfg.PrewarmRate {
				r.enforceMemBudget(r.ociPool.EstimatedWorkerMB())
				r.ociPool.PrewarmAsync(fnID)
			}
			if w := r.wasmPool.TryAcquireWarm(fnID); w != nil {
				return w, r.wasmPool, false, nil
			}
			r.enforceMemBudget(r.wasmPool.EstimatedWorkerMB())
			w, cold, err := r.wasmPool.AcquireOrSpawn(ctx, fnID)
			return w, r.wasmPool, cold, err
		}

		// 3. Steady-state overflow path (OCI already active/warming for fnID, no spike):
		if w := r.wasmPool.TryAcquireWarm(fnID); w != nil {
			return w, r.wasmPool, false, nil
		}
		if r.ociPool.CanSpawn() {
			r.enforceMemBudget(r.ociPool.EstimatedWorkerMB())
			w, cold, err := r.ociPool.AcquireOrSpawn(ctx, fnID)
			return w, r.ociPool, cold, err
		}
		r.enforceMemBudget(r.wasmPool.EstimatedWorkerMB())
		w, cold, err := r.wasmPool.AcquireOrSpawn(ctx, fnID)
		return w, r.wasmPool, cold, err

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

	fnID := req.URL.Query().Get("fn")
	if fnID == "" {
		fnID = "fn-00"
	}

	ewmaStats := r.ewma.RecordArrival(arrival)

	ctx, cancel := context.WithTimeout(req.Context(), r.cfg.ReqTimeout)
	defer cancel()

	worker, pool, isCold, err := r.selectWorker(ctx, fnID, ewmaStats)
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

	// Capture RSS and live pool counts outside the latency measurement window.
	rssMB := pool.FallbackRSSMB(worker)
	wSt := r.wasmPool.Stats()
	oSt := r.ociPool.Stats()
	liveWorkers := wSt.Active + oSt.Active
	busyWorkers := wSt.Busy + oSt.Busy
	totalPoolRSS := wSt.TotalRSSMB + oSt.TotalRSSMB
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
			LiveWorkers:        liveWorkers,
			BusyWorkers:        busyWorkers,
			TotalPoolRSSMB:     totalPoolRSS,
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
		LiveWorkers:    liveWorkers,
		BusyWorkers:    busyWorkers,
		TotalPoolRSSMB: totalPoolRSS,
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
