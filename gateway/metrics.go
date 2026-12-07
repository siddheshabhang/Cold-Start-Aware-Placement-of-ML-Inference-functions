package main

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"
)

// MetricRecord matches the per-request CSV schema:
// timestamp,mode,runtime_used,is_cold_start,total_latency_ms,inference_latency_ms,worker_rss_mb,live_workers,busy_workers,total_pool_rss_mb
type MetricRecord struct {
	Timestamp          time.Time
	Mode               string
	RuntimeUsed        string
	IsColdStart        bool
	TotalLatencyMs     float64
	InferenceLatencyMs float64
	WorkerRSSMB        float64
	LiveWorkers        int
	BusyWorkers        int
	TotalPoolRSSMB     float64
}

// CSVLogger writes per-request records thread-safely to disk.
type CSVLogger struct {
	mu     sync.Mutex
	file   *os.File
	writer *csv.Writer
}

var csvHeader = []string{
	"timestamp",
	"mode",
	"runtime_used",
	"is_cold_start",
	"total_latency_ms",
	"inference_latency_ms",
	"worker_rss_mb",
	"live_workers",
	"busy_workers",
	"total_pool_rss_mb",
}

// NewCSVLogger opens (or creates) the CSV file and writes the header if empty.
func NewCSVLogger(path string) (*CSVLogger, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("create csv parent dir: %w", err)
	}

	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("open csv %s: %w", path, err)
	}

	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}

	w := csv.NewWriter(f)
	if info.Size() == 0 {
		if err := w.Write(csvHeader); err != nil {
			_ = f.Close()
			return nil, fmt.Errorf("write csv header: %w", err)
		}
		w.Flush()
		if err := w.Error(); err != nil {
			_ = f.Close()
			return nil, err
		}
	}

	return &CSVLogger{
		file:   f,
		writer: w,
	}, nil
}

// Log appends a single record and flushes immediately.
func (l *CSVLogger) Log(r MetricRecord) error {
	l.mu.Lock()
	defer l.mu.Unlock()

	row := []string{
		r.Timestamp.UTC().Format(time.RFC3339Nano),
		r.Mode,
		r.RuntimeUsed,
		strconv.FormatBool(r.IsColdStart),
		fmt.Sprintf("%.3f", r.TotalLatencyMs),
		fmt.Sprintf("%.3f", r.InferenceLatencyMs),
		fmt.Sprintf("%.2f", r.WorkerRSSMB),
		strconv.Itoa(r.LiveWorkers),
		strconv.Itoa(r.BusyWorkers),
		fmt.Sprintf("%.2f", r.TotalPoolRSSMB),
	}
	if err := l.writer.Write(row); err != nil {
		return err
	}
	l.writer.Flush()
	return l.writer.Error()
}

// Close flushes and closes the underlying CSV file.
func (l *CSVLogger) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()

	l.writer.Flush()
	return l.file.Close()
}
