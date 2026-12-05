package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"
)

func main() {
	var (
		port            = flag.Int("port", 8080, "HTTP listen port")
		modeStr         = flag.String("mode", "hybrid-ewma", "Placement mode: all-wasm | all-container | keep-warm-container | hybrid-no-ewma | hybrid-ewma")
		idleTimeout     = flag.Duration("idle-timeout", 15*time.Second, "Scale-to-zero idle timeout for warm workers")
		spawnTimeout    = flag.Duration("spawn-timeout", 30*time.Second, "Max time to wait for a cold worker to become ready")
		reqTimeout      = flag.Duration("req-timeout", 60*time.Second, "Per-request end-to-end timeout")
		maxWASM         = flag.Int("max-wasm", 6, "Max concurrent WASM worker instances")
		maxOCI          = flag.Int("max-oci", 6, "Max concurrent OCI container worker instances")
		memBudgetMB     = flag.Float64("mem-budget-mb", 300.0, "Global worker RSS memory cap (MB); triggers LRU eviction of idle workers")
		memPressureMB   = flag.Float64("mem-pressure-mb", 250.0, "Total worker RSS (MB) above which OCI spawns are suppressed")
		ewmaAlpha       = flag.Float64("ewma-alpha", 0.2, "EWMA smoothing factor (0 < alpha <= 1)")
		spikeMultiplier = flag.Float64("spike-multiplier", 1.8, "Instantaneous/EWMA ratio threshold for spike detection")
		spikeMinRate    = flag.Float64("spike-min-rate", 2.0, "Minimum arrival rate (req/s) to classify as a spike")
		baselineFloor   = flag.Float64("baseline-floor", 1.0, "Minimum EWMA baseline floor (req/s)")
		prewarmRate     = flag.Float64("prewarm-rate", 1.5, "Arrival rate (req/s) to trigger async OCI prewarming in hybrid-ewma mode")
		asyncPrewarm    = flag.Bool("async-prewarm", true, "Asynchronously prewarm OCI workers in hybrid modes")
		wasmtimeBin     = flag.String("wasmtime-bin", "wasmtime", "Path to wasmtime executable")
		wasmBin         = flag.String("wasm-bin", "../workers/wasm-worker/wasm-worker-simd128.cwasm", "Path to compiled wasm-worker.wasm or precompiled .cwasm")
		modelsDir       = flag.String("models-dir", "../models", "Host directory containing mobilenetv2-int8.onnx")
		ociRuntime      = flag.String("oci-runtime", "containerd", "OCI runtime backend: containerd | crun | runc | docker")
		ociBundle       = flag.String("oci-bundle", "../oci-bundle/serve", "Path to OCI bundle directory (used by crun/runc)")
		ociBinary       = flag.String("oci-binary", "../oci-bundle/rootfs/usr/local/bin/oci-worker", "Static oci-worker binary path (used by containerd)")
		ctrImage        = flag.String("ctr-image", "docker.io/library/alpine:3.21", "Base OCI image cached in containerd")
		ociImage        = flag.String("oci-image", "oci-worker:latest", "OCI container image tag (used when --oci-runtime=docker)")
		csvOut          = flag.String("csv-out", "../benchmark/results/metrics.csv", "Output CSV path for per-request metrics")
	)
	flag.Parse()

	mode := PlacementMode(*modeStr)
	switch mode {
	case ModeAllWASM, ModeAllContainer, ModeKeepWarmContainer, ModeHybridNoEWMA, ModeHybridEWMA, ModeHybrid:
	default:
		log.Fatalf("Invalid --mode %q (must be all-wasm, all-container, keep-warm-container, hybrid-no-ewma, or hybrid-ewma)", *modeStr)
	}

	absWasmBin, err := filepath.Abs(*wasmBin)
	if err != nil {
		log.Fatalf("Resolve --wasm-bin: %v", err)
	}
	absModelsDir, err := filepath.Abs(*modelsDir)
	if err != nil {
		log.Fatalf("Resolve --models-dir: %v", err)
	}
	absCSVOut, err := filepath.Abs(*csvOut)
	if err != nil {
		log.Fatalf("Resolve --csv-out: %v", err)
	}
	absOCIBundle, err := filepath.Abs(*ociBundle)
	if err != nil {
		log.Fatalf("Resolve --oci-bundle: %v", err)
	}
	absOCIBinary, err := filepath.Abs(*ociBinary)
	if err != nil {
		log.Fatalf("Resolve --oci-binary: %v", err)
	}

	switch *ociRuntime {
	case "containerd", "crun", "runc", "docker":
	default:
		log.Fatalf("Invalid --oci-runtime %q (must be containerd, crun, runc, or docker)", *ociRuntime)
	}

	if _, err := os.Stat(absWasmBin); err != nil {
		log.Fatalf("WASM binary not found at %s: %v", absWasmBin, err)
	}
	if _, err := os.Stat(filepath.Join(absModelsDir, "mobilenetv2-int8.onnx")); err != nil {
		log.Fatalf("ONNX model not found in %s: %v", absModelsDir, err)
	}

	csvLogger, err := NewCSVLogger(absCSVOut)
	if err != nil {
		log.Fatalf("Init CSV logger: %v", err)
	}
	defer csvLogger.Close()

	wasmCfg := WorkerConfig{
		WasmtimeBin:  *wasmtimeBin,
		WasmBinPath:  absWasmBin,
		ModelsDir:    absModelsDir,
		OCIRuntime:   *ociRuntime,
		OCIBundleDir: absOCIBundle,
		OCIBinary:    absOCIBinary,
		CTRBaseImage: *ctrImage,
		OCIImage:     *ociImage,
		MaxWASM:      *maxWASM,
		MaxOCI:       *maxOCI,
		IdleTimeout:  *idleTimeout,
		SpawnTimeout: *spawnTimeout,
	}
	ociCfg := wasmCfg
	if mode == ModeKeepWarmContainer {
		// Keep-warm baseline: never reap idle containers on timeout; only LRU-evict under --mem-budget-mb.
		ociCfg.IdleTimeout = 0
	}

	ewma := NewEWMADetector(*ewmaAlpha, *spikeMultiplier, *spikeMinRate, *baselineFloor)
	wasmPool := NewWorkerPool(RuntimeWASM, wasmCfg, *maxWASM)
	ociPool := NewWorkerPool(RuntimeContainer, ociCfg, *maxOCI)

	router := NewRouter(
		RouterConfig{
			Mode:          mode,
			MemBudgetMB:   *memBudgetMB,
			MemPressureMB: *memPressureMB,
			PrewarmRate:   *prewarmRate,
			AsyncPrewarm:  *asyncPrewarm,
			ReqTimeout:    *reqTimeout,
		},
		ewma,
		wasmPool,
		ociPool,
		csvLogger,
	)

	mux := http.NewServeMux()
	mux.HandleFunc("/infer", router.HandleInfer)
	mux.HandleFunc("/health", router.HandleHealth)
	mux.HandleFunc("/admin/reset", router.HandleReset)

	addr := fmt.Sprintf("127.0.0.1:%d", *port)
	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}

	// Graceful shutdown on Ctrl+C / SIGTERM so zero orphan workers/containers leak RAM.
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		<-sigCh
		log.Printf("[gateway] Shutdown signal received — draining server & terminating all workers...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
		ewma.Stop()
		wasmPool.Shutdown()
		ociPool.Shutdown()
		_ = csvLogger.Close()
		log.Printf("[gateway] Clean shutdown complete.")
		os.Exit(0)
	}()

	log.Printf("═══════════════════════════════════════════════════════════════")
	log.Printf("  Cold-Start-Aware ML Placement Gateway")
	log.Printf("  Listen       : http://%s", addr)
	log.Printf("  Mode         : %s", mode)
	log.Printf("  Idle Timeout : %s (scale-to-zero)", *idleTimeout)
	log.Printf("  Pool Limits  : max-wasm=%d  max-oci=%d  mem-pressure=%.0fMB", *maxWASM, *maxOCI, *memPressureMB)
	log.Printf("  EWMA Config  : alpha=%.2f  spike-mult=%.2fx  min-rate=%.1f rps  async-prewarm=%v",
		*ewmaAlpha, *spikeMultiplier, *spikeMinRate, *asyncPrewarm)
	log.Printf("  WASM Binary  : %s", absWasmBin)
	log.Printf("  OCI Runtime  : %s (bundle=%s)", *ociRuntime, absOCIBundle)
	log.Printf("  Models Dir   : %s", absModelsDir)
	log.Printf("  CSV Output   : %s", absCSVOut)
	log.Printf("═══════════════════════════════════════════════════════════════")

	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("HTTP server error: %v", err)
	}
}
