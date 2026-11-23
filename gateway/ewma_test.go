package main

import (
	"testing"
	"time"
)

func TestEWMASpikeDetection(t *testing.T) {
	det := NewEWMADetector(0.2, 1.8, 2.0, 1.0)
	defer det.Stop()

	now := time.Now()
	// Single arrival after idle: instRate = 1.0 (< minSpikeRate 2.0) -> not a spike.
	s1 := det.RecordArrival(now)
	if s1.IsSpike {
		t.Fatalf("expected no spike on single arrival, got %+v", s1)
	}

	// Burst of 2 more arrivals within 100ms: instRate = 3.0 > 1.8 * 1.0 -> spike!
	det.RecordArrival(now.Add(20 * time.Millisecond))
	s3 := det.RecordArrival(now.Add(50 * time.Millisecond))
	if !s3.IsSpike {
		t.Fatalf("expected spike on burst of 3 req/s from idle, got %+v", s3)
	}
	if s3.TotalArrivals != 3 {
		t.Fatalf("expected totalArrivals=3, got %d", s3.TotalArrivals)
	}

	det.Reset()
	after := det.Stats()
	if after.TotalArrivals != 0 || after.IsSpike {
		t.Fatalf("expected clean reset, got %+v", after)
	}
}

func TestParseDockerMemMB(t *testing.T) {
	cases := []struct {
		raw  string
		want float64
		ok   bool
	}{
		{"45.2MiB / 2.5GiB", 45.2, true},
		{"1.5GiB / 2.5GiB", 1536.0, true},
		{"512KiB / 2.5GiB", 0.5, true},
		{"-- / --", 0, false},
	}
	for _, tc := range cases {
		got, ok := parseDockerMemMB(tc.raw)
		if ok != tc.ok {
			t.Fatalf("parseDockerMemMB(%q) ok=%v, want %v", tc.raw, ok, tc.ok)
		}
		if ok && (got < tc.want-0.01 || got > tc.want+0.01) {
			t.Fatalf("parseDockerMemMB(%q) = %.3f, want %.3f", tc.raw, got, tc.want)
		}
	}
}
