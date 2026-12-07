package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// RuntimeKind identifies the underlying execution sandbox.
type RuntimeKind string

const (
	RuntimeWASM      RuntimeKind = "wasm"
	RuntimeContainer RuntimeKind = "container"
)

// WorkerConfig holds paths and limits shared by WorkerPool instances.
type WorkerConfig struct {
	WasmtimeBin  string
	WasmBinPath  string
	ModelsDir    string
	OCIRuntime   string // "containerd", "crun", "runc", or "docker"
	OCIBundleDir string // OCI bundle directory for crun/runc
	OCIBinary    string // Static oci-worker binary path (used by containerd)
	CTRBaseImage string // Base OCI image cached in containerd (default alpine:3.21)
	OCIImage     string // Docker image tag (used when OCIRuntime == "docker")
	MaxWASM      int
	MaxOCI       int
	IdleTimeout  time.Duration
	SpawnTimeout time.Duration
}

// WorkerResponse is the JSON emitted by wasm-worker / oci-worker per request.
type WorkerResponse struct {
	ClassID     int     `json:"class_id"`
	Label       string  `json:"label"`
	Confidence  float64 `json:"confidence"`
	InferenceMs float64 `json:"inference_ms"`
	Error       string  `json:"error,omitempty"`
}

type readyBanner struct {
	Status string  `json:"status"`
	LoadMs float64 `json:"load_ms"`
}

// Worker represents one persistent warm worker process (Wasmtime or OCI container).
type Worker struct {
	ID            string
	FunctionID    string
	Runtime       RuntimeKind
	OCIRuntime    string
	ContainerName string

	cmd          *exec.Cmd
	stdin        io.WriteCloser
	stdout       *bufio.Reader
	stderrBuf    *bytes.Buffer
	pid          int
	containerPID int

	mu       sync.Mutex
	busy     bool
	dead     bool
	lastUsed time.Time
	loadMs   float64
	reqCount uint64

	rssBits uint64 // math.Float64bits-free: stored as milli-MB int via atomic
}

func (w *Worker) setRSSMB(mb float64) {
	if mb < 0 {
		mb = 0
	}
	atomic.StoreUint64(&w.rssBits, uint64(mb*1000.0))
}

func (w *Worker) RSSMB() float64 {
	return float64(atomic.LoadUint64(&w.rssBits)) / 1000.0
}

// Infer sends a single-line JSON payload to the warm worker and reads one line back.
func (w *Worker) Infer(payload []byte) (WorkerResponse, error) {
	// Ensure compact single-line JSON (NDJSON protocol).
	var compact bytes.Buffer
	if err := json.Compact(&compact, payload); err != nil {
		return WorkerResponse{}, fmt.Errorf("invalid request JSON: %w", err)
	}
	compact.WriteByte('\n')

	if _, err := w.stdin.Write(compact.Bytes()); err != nil {
		return WorkerResponse{}, fmt.Errorf("write to worker %s stdin: %w", w.ID, err)
	}

	line, err := w.stdout.ReadBytes('\n')
	if err != nil {
		return WorkerResponse{}, fmt.Errorf("read from worker %s stdout: %w (stderr: %s)",
			w.ID, err, strings.TrimSpace(w.stderrBuf.String()))
	}

	var resp WorkerResponse
	if err := json.Unmarshal(bytes.TrimSpace(line), &resp); err != nil {
		return WorkerResponse{}, fmt.Errorf("decode worker %s response %q: %w", w.ID, string(line), err)
	}
	if resp.Error != "" {
		return resp, errors.New(resp.Error)
	}

	w.mu.Lock()
	w.reqCount++
	w.lastUsed = time.Now()
	w.mu.Unlock()

	return resp, nil
}

// RefreshRSS queries the live memory footprint of this worker outside the hot path.
// On Linux, both Wasmtime and crun/runc workers are measured identically via /proc/<pid>/smaps_rollup.
func (w *Worker) RefreshRSS() float64 {
	var mb float64
	if w.Runtime == RuntimeWASM {
		if w.pid <= 0 {
			return w.RSSMB()
		}
		if runtime.GOOS == "linux" {
			if procMB, ok := readProcRSSMB(w.pid); ok {
				w.setRSSMB(procMB)
				return procMB
			}
		}
		out, err := exec.Command("ps", "-o", "rss=", "-p", strconv.Itoa(w.pid)).Output()
		if err != nil {
			return w.RSSMB()
		}
		kb, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
		if err != nil {
			return w.RSSMB()
		}
		mb = kb / 1024.0
	} else if w.OCIRuntime == "crun" || w.OCIRuntime == "runc" || w.OCIRuntime == "containerd" {
		if w.ContainerName == "" {
			return w.RSSMB()
		}
		targetPID := w.containerPID
		if targetPID <= 0 {
			if w.OCIRuntime == "containerd" {
				targetPID = queryCTRTaskPID(w.ContainerName)
			} else {
				targetPID = queryOCIContainerPID(w.OCIRuntime, w.ContainerName)
			}
			if targetPID > 0 {
				w.containerPID = targetPID
			}
		}
		if targetPID <= 0 {
			return w.RSSMB()
		}
		if procMB, ok := readProcRSSMB(targetPID); ok {
			mb = procMB
		} else {
			return w.RSSMB()
		}
	} else {
		if w.ContainerName == "" {
			return w.RSSMB()
		}
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		out, err := exec.CommandContext(
			ctx, "docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", w.ContainerName,
		).Output()
		if err != nil {
			return w.RSSMB()
		}
		parsed, ok := parseDockerMemMB(string(out))
		if !ok {
			return w.RSSMB()
		}
		mb = parsed
	}
	w.setRSSMB(mb)
	return mb
}

// Close gracefully terminates the worker process/container.
func (w *Worker) Close() {
	w.mu.Lock()
	if w.dead {
		w.mu.Unlock()
		return
	}
	w.dead = true
	w.mu.Unlock()

	if w.stdin != nil {
		_ = w.stdin.Close()
	}

	done := make(chan error, 1)
	go func() {
		done <- w.cmd.Wait()
	}()

	select {
	case <-done:
	case <-time.After(1500 * time.Millisecond):
		if w.cmd.Process != nil {
			_ = w.cmd.Process.Kill()
		}
		<-done
	}

	if w.Runtime == RuntimeContainer && w.ContainerName != "" {
		// Ensure no orphan container remains.
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		if w.OCIRuntime == "crun" || w.OCIRuntime == "runc" {
			_ = exec.CommandContext(ctx, w.OCIRuntime, "delete", "-f", w.ContainerName).Run()
		} else if w.OCIRuntime == "containerd" {
			_ = exec.CommandContext(ctx, "ctr", "tasks", "kill", "-s", "SIGKILL", w.ContainerName).Run()
			_ = exec.CommandContext(ctx, "ctr", "tasks", "delete", "-f", w.ContainerName).Run()
			_ = exec.CommandContext(ctx, "ctr", "containers", "rm", w.ContainerName).Run()
		} else {
			_ = exec.CommandContext(ctx, "docker", "rm", "-f", w.ContainerName).Run()
		}
	}
}

// WorkerPool manages a bounded pool of persistent workers with scale-to-zero.
type WorkerPool struct {
	runtime      RuntimeKind
	cfg          WorkerConfig
	maxInstances int

	mu          sync.Mutex
	workers     []*Worker
	spawning    int
	seq         uint64
	notifyCh    chan struct{}
	stopCh      chan struct{}
	lastKnownMB float64 // fallback RSS if first docker stats sample is still in flight
}

// PoolStats summarizes live pool capacity and memory usage.
type PoolStats struct {
	Runtime    RuntimeKind `json:"runtime"`
	Active     int         `json:"active"`
	Idle       int         `json:"idle"`
	Busy       int         `json:"busy"`
	Spawning   int         `json:"spawning"`
	Max        int         `json:"max"`
	TotalRSSMB float64     `json:"total_rss_mb"`
}

func NewWorkerPool(runtime RuntimeKind, cfg WorkerConfig, maxInstances int) *WorkerPool {
	fallback := 74.0
	if runtime == RuntimeContainer {
		if strings.Contains(cfg.OCIBinary, "musl") {
			fallback = 24.0
		} else {
			fallback = 86.0
		}
	}
	p := &WorkerPool{
		runtime:      runtime,
		cfg:          cfg,
		maxInstances: maxInstances,
		workers:      make([]*Worker, 0, maxInstances),
		notifyCh:     make(chan struct{}),
		stopCh:       make(chan struct{}),
		lastKnownMB:  fallback,
	}
	go p.reaperLoop()
	go p.rssSamplerLoop()
	return p
}

func (p *WorkerPool) broadcastLocked() {
	close(p.notifyCh)
	p.notifyCh = make(chan struct{})
}

// Stats returns a snapshot of pool utilization.
func (p *WorkerPool) Stats() PoolStats {
	p.mu.Lock()
	defer p.mu.Unlock()

	idle, busy := 0, 0
	totalRSS := 0.0
	for _, w := range p.workers {
		w.mu.Lock()
		isBusy := w.busy
		w.mu.Unlock()
		if isBusy {
			busy++
		} else {
			idle++
		}
		rss := w.RSSMB()
		if rss == 0 {
			rss = p.lastKnownMB
		}
		totalRSS += rss
	}
	return PoolStats{
		Runtime:    p.runtime,
		Active:     len(p.workers),
		Idle:       idle,
		Busy:       busy,
		Spawning:   p.spawning,
		Max:        p.maxInstances,
		TotalRSSMB: float64(int(totalRSS*100)) / 100.0,
	}
}

// ActiveOrSpawning returns how many workers exist or are currently booting.
func (p *WorkerPool) ActiveOrSpawning() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.workers) + p.spawning
}

// EstimatedWorkerMB returns the last measured RSS (or runtime default) for budget accounting.
func (p *WorkerPool) EstimatedWorkerMB() float64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.lastKnownMB
}

// CanSpawn reports whether this pool has headroom to launch another instance.
func (p *WorkerPool) CanSpawn() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.workers)+p.spawning < p.maxInstances
}

// ActiveOrSpawningFor returns how many workers exist for fnID (or are booting).
func (p *WorkerPool) ActiveOrSpawningFor(fnID string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := p.spawning
	for _, w := range p.workers {
		if w.FunctionID == fnID {
			n++
		}
	}
	return n
}

// EvictOldestIdle removes and closes the least-recently-used idle worker.
// Returns true if a worker was evicted.
func (p *WorkerPool) EvictOldestIdle() bool {
	p.mu.Lock()
	victim := p.findOldestIdleLocked("")
	if victim == nil {
		p.mu.Unlock()
		return false
	}
	p.removeWorkerLocked(victim)
	p.broadcastLocked()
	p.mu.Unlock()
	log.Printf("[lru] Evicting idle %s worker %s (fn=%s, rss=%.1fMB)",
		victim.Runtime, victim.ID, victim.FunctionID, victim.RSSMB())
	go victim.Close()
	return true
}

func (p *WorkerPool) findOldestIdleLocked(excludeFn string) *Worker {
	var oldest *Worker
	for _, w := range p.workers {
		if excludeFn != "" && w.FunctionID == excludeFn {
			continue
		}
		w.mu.Lock()
		idle := !w.busy && !w.dead
		lu := w.lastUsed
		w.mu.Unlock()
		if !idle {
			continue
		}
		if oldest == nil || lu.Before(oldest.lastUsed) {
			oldest = w
		}
	}
	return oldest
}

// TryAcquireWarm grabs an idle warm worker matching fnID immediately without blocking or spawning.
func (p *WorkerPool) TryAcquireWarm(fnID string) *Worker {
	p.mu.Lock()
	defer p.mu.Unlock()

	for _, w := range p.workers {
		if w.FunctionID != fnID {
			continue
		}
		w.mu.Lock()
		if !w.busy && !w.dead {
			w.busy = true
			w.mu.Unlock()
			return w
		}
		w.mu.Unlock()
	}
	return nil
}

// AcquireOrSpawn returns a warm worker for fnID if available, spawns a new cold worker
// (LRU-evicting an idle worker from another function if at maxInstances), or waits.
func (p *WorkerPool) AcquireOrSpawn(ctx context.Context, fnID string) (*Worker, bool, error) {
	for {
		p.mu.Lock()

		// 1. Reuse any idle warm worker for this exact function.
		for _, w := range p.workers {
			if w.FunctionID != fnID {
				continue
			}
			w.mu.Lock()
			if !w.busy && !w.dead {
				w.busy = true
				w.mu.Unlock()
				p.mu.Unlock()
				return w, false, nil
			}
			w.mu.Unlock()
		}

		// 2. If at capacity, LRU-evict an idle worker belonging to another function.
		if len(p.workers)+p.spawning >= p.maxInstances {
			if victim := p.findOldestIdleLocked(fnID); victim != nil {
				p.removeWorkerLocked(victim)
				p.broadcastLocked()
				go victim.Close()
			}
		}

		// 3. Spawn a new worker if below maxInstances cap.
		if len(p.workers)+p.spawning < p.maxInstances {
			p.spawning++
			p.seq++
			id := fmt.Sprintf("%s-%d", p.runtime, p.seq)
			p.mu.Unlock()

			w, err := p.spawnWorker(ctx, id, fnID)
			p.mu.Lock()
			p.spawning--
			if err != nil {
				p.broadcastLocked()
				p.mu.Unlock()
				return nil, true, err
			}
			w.busy = true
			w.lastUsed = time.Now()
			p.workers = append(p.workers, w)
			p.broadcastLocked()
			p.mu.Unlock()

			// Sample RSS in background so hot path is never delayed.
			go func(worker *Worker) {
				if mb := worker.RefreshRSS(); mb > 0 {
					p.mu.Lock()
					p.lastKnownMB = mb
					p.mu.Unlock()
				}
			}(w)

			return w, true, nil
		}

		// 4. Pool is at capacity and all workers are busy — wait for a release.
		waitCh := p.notifyCh
		p.mu.Unlock()

		select {
		case <-waitCh:
			continue
		case <-ctx.Done():
			return nil, false, ctx.Err()
		}
	}
}

// Release returns a worker to the warm pool, or evicts and closes it if broken.
func (p *WorkerPool) Release(w *Worker, broken bool) {
	p.mu.Lock()
	if broken {
		p.removeWorkerLocked(w)
		p.broadcastLocked()
		p.mu.Unlock()
		go w.Close()
		return
	}
	w.mu.Lock()
	w.busy = false
	w.lastUsed = time.Now()
	w.mu.Unlock()
	p.broadcastLocked()
	p.mu.Unlock()
}

// PrewarmAsync starts 1 idle worker for fnID in the background if none exists for fnID.
func (p *WorkerPool) PrewarmAsync(fnID string) {
	p.mu.Lock()
	if p.maxInstances <= 0 {
		p.mu.Unlock()
		return
	}
	for _, w := range p.workers {
		if w.FunctionID == fnID {
			p.mu.Unlock()
			return
		}
	}
	if len(p.workers)+p.spawning >= p.maxInstances {
		if victim := p.findOldestIdleLocked(fnID); victim != nil {
			p.removeWorkerLocked(victim)
			p.broadcastLocked()
			go victim.Close()
		} else {
			p.mu.Unlock()
			return
		}
	}
	p.spawning++
	p.seq++
	id := fmt.Sprintf("%s-%d", p.runtime, p.seq)
	p.mu.Unlock()

	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), p.cfg.SpawnTimeout)
		defer cancel()

		log.Printf("[prewarm] Asynchronously warming %s worker (%s, fn=%s)...", p.runtime, id, fnID)
		w, err := p.spawnWorker(ctx, id, fnID)

		p.mu.Lock()
		p.spawning--
		if err != nil {
			log.Printf("[prewarm] Failed to prewarm %s: %v", id, err)
			p.broadcastLocked()
			p.mu.Unlock()
			return
		}
		w.busy = false
		w.lastUsed = time.Now()
		p.workers = append(p.workers, w)
		p.broadcastLocked()
		p.mu.Unlock()

		if mb := w.RefreshRSS(); mb > 0 {
			p.mu.Lock()
			p.lastKnownMB = mb
			p.mu.Unlock()
		}
		log.Printf("[prewarm] Worker %s ready (model_load=%.1fms, rss=%.1fMB)", id, w.loadMs, w.RSSMB())
	}()
}

// FallbackRSSMB returns the worker's live RSS or the pool's last measured value.
func (p *WorkerPool) FallbackRSSMB(w *Worker) float64 {
	if rss := w.RSSMB(); rss > 0 {
		return rss
	}
	// Quick synchronous ps for WASM (sub-3ms) after inference has already finished.
	if w.Runtime == RuntimeWASM {
		if rss := w.RefreshRSS(); rss > 0 {
			p.mu.Lock()
			p.lastKnownMB = rss
			p.mu.Unlock()
			return rss
		}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.lastKnownMB
}

// ScaleToZeroNow immediately terminates all idle workers (used by /admin/reset).
func (p *WorkerPool) ScaleToZeroNow() int {
	p.mu.Lock()
	toClose := make([]*Worker, 0)
	kept := make([]*Worker, 0, len(p.workers))
	for _, w := range p.workers {
		w.mu.Lock()
		busy := w.busy
		w.mu.Unlock()
		if busy {
			kept = append(kept, w)
		} else {
			toClose = append(toClose, w)
		}
	}
	p.workers = kept
	p.broadcastLocked()
	p.mu.Unlock()

	for _, w := range toClose {
		w.Close()
	}
	return len(toClose)
}

// Shutdown stops background loops and tears down every worker cleanly.
func (p *WorkerPool) Shutdown() {
	select {
	case <-p.stopCh:
	default:
		close(p.stopCh)
	}

	p.mu.Lock()
	all := p.workers
	p.workers = nil
	p.mu.Unlock()

	var wg sync.WaitGroup
	for _, w := range all {
		wg.Add(1)
		go func(worker *Worker) {
			defer wg.Done()
			worker.Close()
		}(w)
	}
	wg.Wait()
}

func (p *WorkerPool) removeWorkerLocked(target *Worker) {
	for i, w := range p.workers {
		if w == target {
			p.workers = append(p.workers[:i], p.workers[i+1:]...)
			return
		}
	}
}

func (p *WorkerPool) reaperLoop() {
	ticker := time.NewTicker(1 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			if p.cfg.IdleTimeout <= 0 {
				continue
			}
			now := time.Now()
			p.mu.Lock()
			var expired []*Worker
			kept := p.workers[:0]
			for _, w := range p.workers {
				w.mu.Lock()
				idleExpired := !w.busy && now.Sub(w.lastUsed) >= p.cfg.IdleTimeout
				w.mu.Unlock()
				if idleExpired {
					expired = append(expired, w)
				} else {
					kept = append(kept, w)
				}
			}
			p.workers = kept
			if len(expired) > 0 {
				p.broadcastLocked()
			}
			p.mu.Unlock()

			for _, w := range expired {
				log.Printf("[reaper] Scale-to-zero evicting idle worker %s (runtime=%s, rss=%.1fMB)",
					w.ID, w.Runtime, w.RSSMB())
				go w.Close()
			}
		case <-p.stopCh:
			return
		}
	}
}

func (p *WorkerPool) rssSamplerLoop() {
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			p.mu.Lock()
			snapshot := make([]*Worker, len(p.workers))
			copy(snapshot, p.workers)
			p.mu.Unlock()

			for _, w := range snapshot {
				if mb := w.RefreshRSS(); mb > 0 {
					p.mu.Lock()
					p.lastKnownMB = mb
					p.mu.Unlock()
				}
			}
		case <-p.stopCh:
			return
		}
	}
}

func (p *WorkerPool) spawnWorker(ctx context.Context, id, fnID string) (*Worker, error) {
	var cmd *exec.Cmd
	containerName := ""
	ociRuntime := p.cfg.OCIRuntime
	if ociRuntime == "" {
		ociRuntime = "containerd"
	}

	if p.runtime == RuntimeWASM {
		args := []string{"run"}
		if strings.HasSuffix(p.cfg.WasmBinPath, ".cwasm") {
			args = append(args, "--allow-precompiled")
		}
		args = append(args,
			"--dir", fmt.Sprintf("%s::/models", p.cfg.ModelsDir),
			"--",
			p.cfg.WasmBinPath,
			"--serve",
		)
		cmd = exec.Command(p.cfg.WasmtimeBin, args...)
	} else if ociRuntime == "containerd" {
		containerName = fmt.Sprintf("ml-oci-%d-%s", os.Getpid(), id)
		baseImg := p.cfg.CTRBaseImage
		if baseImg == "" {
			baseImg = "docker.io/library/alpine:3.21"
		}
		cmd = exec.Command(
			"ctr", "run", "--rm",
			"--runtime", "io.containerd.runc.v2",
			"--mount", fmt.Sprintf("type=bind,src=%s,dst=/models,options=rbind:ro", p.cfg.ModelsDir),
			"--mount", fmt.Sprintf("type=bind,src=%s,dst=/usr/local/bin/oci-worker,options=rbind:ro", p.cfg.OCIBinary),
			baseImg,
			containerName,
			"/usr/local/bin/oci-worker", "--serve",
		)
	} else if ociRuntime == "crun" || ociRuntime == "runc" {
		containerName = fmt.Sprintf("ml-oci-%d-%s", os.Getpid(), id)
		cmd = exec.Command(
			ociRuntime, "run",
			"--bundle", p.cfg.OCIBundleDir,
			containerName,
		)
	} else {
		containerName = fmt.Sprintf("ml-oci-%d-%s", os.Getpid(), id)
		cmd = exec.Command(
			"docker", "run", "--rm", "-i",
			"--name", containerName,
			"-v", fmt.Sprintf("%s:/models:ro", p.cfg.ModelsDir),
			p.cfg.OCIImage,
			"--serve",
		)
	}

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("stdin pipe for %s: %w", id, err)
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("stdout pipe for %s: %w", id, err)
	}
	var stderrBuf bytes.Buffer
	cmd.Stderr = &stderrBuf

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start %s: %w", id, err)
	}

	w := &Worker{
		ID:            id,
		FunctionID:    fnID,
		Runtime:       p.runtime,
		OCIRuntime:    ociRuntime,
		ContainerName: containerName,
		cmd:           cmd,
		stdin:         stdin,
		stdout:        bufio.NewReaderSize(stdoutPipe, 1<<20), // 1 MB read buffer
		stderrBuf:     &stderrBuf,
		pid:           cmd.Process.Pid,
		lastUsed:      time.Now(),
	}

	// Wait for the {"status":"ready","load_ms":...} banner with timeout.
	readyCh := make(chan error, 1)
	go func() {
		line, readErr := w.stdout.ReadBytes('\n')
		if readErr != nil {
			readyCh <- fmt.Errorf("worker %s exited before ready: %w (stderr: %s)",
				id, readErr, strings.TrimSpace(stderrBuf.String()))
			return
		}
		var b readyBanner
		if unmarshalErr := json.Unmarshal(bytes.TrimSpace(line), &b); unmarshalErr != nil || b.Status != "ready" {
			readyCh <- fmt.Errorf("worker %s unexpected ready banner %q (stderr: %s)",
				id, strings.TrimSpace(string(line)), strings.TrimSpace(stderrBuf.String()))
			return
		}
		w.loadMs = b.LoadMs
		readyCh <- nil
	}()

	spawnCtx, cancel := context.WithTimeout(ctx, p.cfg.SpawnTimeout)
	defer cancel()

	select {
	case err := <-readyCh:
		if err != nil {
			w.Close()
			return nil, err
		}
		return w, nil
	case <-spawnCtx.Done():
		w.Close()
		return nil, fmt.Errorf("timeout waiting for worker %s ready: %w (stderr: %s)",
			id, spawnCtx.Err(), strings.TrimSpace(stderrBuf.String()))
	}
}

// readProcRSSMB reads the Rss field (in MB) from Linux /proc/<pid>/smaps_rollup
// (falling back to /proc/<pid>/status VmRSS if smaps_rollup is unavailable).
func readProcRSSMB(pid int) (float64, bool) {
	if data, err := os.ReadFile(fmt.Sprintf("/proc/%d/smaps_rollup", pid)); err == nil {
		for _, line := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(line, "Rss:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					if kb, err := strconv.ParseFloat(fields[1], 64); err == nil {
						return kb / 1024.0, true
					}
				}
			}
		}
	}
	if data, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid)); err == nil {
		for _, line := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(line, "VmRSS:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					if kb, err := strconv.ParseFloat(fields[1], 64); err == nil {
						return kb / 1024.0, true
					}
				}
			}
		}
	}
	return 0, false
}

// queryCTRTaskPID queries `ctr tasks ls` to find the host PID of a containerd task.
func queryCTRTaskPID(containerName string) int {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "ctr", "tasks", "ls").Output()
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(out), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == containerName {
			if pid, err := strconv.Atoi(fields[1]); err == nil {
				return pid
			}
		}
	}
	return 0
}

// queryOCIContainerPID queries `crun state <id>` or `runc state <id>` for the container's host PID.
func queryOCIContainerPID(ociRuntime, containerName string) int {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, ociRuntime, "state", containerName).Output()
	if err != nil {
		return 0
	}
	var st struct {
		PID int `json:"pid"`
	}
	if err := json.Unmarshal(out, &st); err != nil {
		return 0
	}
	return st.PID
}

// parseDockerMemMB parses strings like "45.2MiB / 2.5GiB" or "1.02GiB / 2.5GiB".
func parseDockerMemMB(raw string) (float64, bool) {
	parts := strings.Split(strings.TrimSpace(raw), "/")
	if len(parts) == 0 {
		return 0, false
	}
	usage := strings.TrimSpace(parts[0])
	if usage == "" || usage == "--" {
		return 0, false
	}

	units := []struct {
		suffix string
		mult   float64
	}{
		{"GiB", 1024.0},
		{"GB", 1000.0},
		{"MiB", 1.0},
		{"MB", 1.0},
		{"KiB", 1.0 / 1024.0},
		{"kB", 1.0 / 1000.0},
		{"KB", 1.0 / 1024.0},
		{"B", 1.0 / (1024.0 * 1024.0)},
	}

	for _, u := range units {
		if strings.HasSuffix(usage, u.suffix) {
			numStr := strings.TrimSpace(strings.TrimSuffix(usage, u.suffix))
			val, err := strconv.ParseFloat(numStr, 64)
			if err != nil {
				return 0, false
			}
			return val * u.mult, true
		}
	}
	return 0, false
}
