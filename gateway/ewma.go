package main

import (
	"math"
	"sync"
	"time"
)

// EWMADetector tracks request arrival rate using a 1-second sliding window
// and an Exponentially Weighted Moving Average (EWMA) baseline to detect
// sudden traffic spikes (high cold-start risk).
//
// Spike condition:
//
//	isSpike = (instRate >= minSpikeRate) &&
//	          (instRate > spikeMultiplier * max(ewmaRate, baselineFloor))
type EWMADetector struct {
	mu              sync.Mutex
	alpha           float64 // EWMA smoothing factor (0 < alpha <= 1)
	spikeMultiplier float64 // ratio threshold over EWMA baseline
	minSpikeRate    float64 // minimum req/s to classify as a spike
	baselineFloor   float64 // floor for EWMA so idle->burst triggers cleanly

	arrivals      []time.Time // sliding 1s window of request arrival timestamps
	ewmaRate      float64     // smoothed arrival rate (req/s)
	lastInstRate  float64     // most recent instantaneous arrival rate (req/s)
	totalArrivals uint64
	stopCh        chan struct{}
}

// EWMAStats is a point-in-time snapshot of detector state.
type EWMAStats struct {
	InstRate      float64 `json:"inst_rate_rps"`
	EWMARate      float64 `json:"ewma_rate_rps"`
	IsSpike       bool    `json:"is_spike"`
	TotalArrivals uint64  `json:"total_arrivals"`
}

// NewEWMADetector creates and starts a background 1s EWMA updater.
func NewEWMADetector(alpha, spikeMultiplier, minSpikeRate, baselineFloor float64) *EWMADetector {
	d := &EWMADetector{
		alpha:           alpha,
		spikeMultiplier: spikeMultiplier,
		minSpikeRate:    minSpikeRate,
		baselineFloor:   baselineFloor,
		arrivals:        make([]time.Time, 0, 128),
		stopCh:          make(chan struct{}),
	}
	go d.tickLoop()
	return d
}

// RecordArrival records a request arrival at `now` and returns the current
// spike evaluation immediately (before waiting for the next 1s EWMA tick).
func (d *EWMADetector) RecordArrival(now time.Time) EWMAStats {
	d.mu.Lock()
	defer d.mu.Unlock()

	d.arrivals = append(d.arrivals, now)
	d.totalArrivals++
	d.pruneLocked(now)

	inst := float64(len(d.arrivals))
	d.lastInstRate = inst
	return d.buildStatsLocked(inst)
}

// Stats returns a read-only snapshot without recording a new arrival.
func (d *EWMADetector) Stats() EWMAStats {
	d.mu.Lock()
	defer d.mu.Unlock()

	d.pruneLocked(time.Now())
	inst := float64(len(d.arrivals))
	d.lastInstRate = inst
	return d.buildStatsLocked(inst)
}

// Reset clears arrival history and EWMA baseline (used by /admin/reset).
func (d *EWMADetector) Reset() {
	d.mu.Lock()
	defer d.mu.Unlock()

	d.arrivals = d.arrivals[:0]
	d.ewmaRate = 0
	d.lastInstRate = 0
	d.totalArrivals = 0
}

// Stop halts the background ticker goroutine.
func (d *EWMADetector) Stop() {
	select {
	case <-d.stopCh:
	default:
		close(d.stopCh)
	}
}

func (d *EWMADetector) tickLoop() {
	ticker := time.NewTicker(1 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case now := <-ticker.C:
			d.mu.Lock()
			d.pruneLocked(now)
			inst := float64(len(d.arrivals))
			d.ewmaRate = d.alpha*inst + (1.0-d.alpha)*d.ewmaRate
			// Snap tiny decaying tails to zero after prolonged idleness.
			if d.ewmaRate < 0.01 && inst == 0 {
				d.ewmaRate = 0
			}
			d.lastInstRate = inst
			d.mu.Unlock()
		case <-d.stopCh:
			return
		}
	}
}

func (d *EWMADetector) pruneLocked(now time.Time) {
	cutoff := now.Add(-1 * time.Second)
	idx := 0
	for idx < len(d.arrivals) && d.arrivals[idx].Before(cutoff) {
		idx++
	}
	if idx > 0 {
		// Copy remaining entries to front to avoid unbounded backing-array growth.
		n := copy(d.arrivals, d.arrivals[idx:])
		d.arrivals = d.arrivals[:n]
	}
}

func (d *EWMADetector) buildStatsLocked(inst float64) EWMAStats {
	baseline := math.Max(d.ewmaRate, d.baselineFloor)
	isSpike := inst >= d.minSpikeRate && inst > d.spikeMultiplier*baseline
	return EWMAStats{
		InstRate:      math.Round(inst*100) / 100,
		EWMARate:      math.Round(d.ewmaRate*100) / 100,
		IsSpike:       isSpike,
		TotalArrivals: d.totalArrivals,
	}
}
