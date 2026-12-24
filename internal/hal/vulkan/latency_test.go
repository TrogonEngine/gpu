//go:build !(js && wasm)

package vulkan

import (
	"errors"
	"testing"
	"time"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

func TestLatencyReportAfter(t *testing.T) {
	timings := []vk.LatencyTimingsFrameReportNV{
		{PresentID: 9}, // the GPU is still busy with it
		{PresentID: 7, InputSampleTimeUs: 100, GpuRenderStartTimeUs: 150, GpuRenderEndTimeUs: 400},
		{PresentID: 5, GpuRenderEndTimeUs: 200},
		{PresentID: 6, GpuRenderEndTimeUs: 300},
	}
	for after, want := range map[uint64]uint64{0: 5, 5: 6, 6: 7, 7: 0} {
		if r, ok := latencyReportAfter(timings, after); r.Frame != want || ok != (want != 0) {
			t.Errorf("after %d: frame %d, %v, want %d", after, r.Frame, ok, want)
		}
	}
	r, _ := latencyReportAfter(timings, 6)
	if r.InputSample != 100*time.Microsecond || r.GPUStart != 150*time.Microsecond || r.GPUEnd != 400*time.Microsecond {
		t.Errorf("times %+v", r)
	}
}

func TestLatencyWithoutFeature(t *testing.T) {
	s := &Surface{device: &Device{}}
	if err := s.SetLatencyMode(hal.LatencyMode{Track: true}); !errors.Is(err, hal.ErrLatencyUnsupported) {
		t.Errorf("mode on a device without the feature: %v", err)
	}
	if err := s.SetLatencyMode(hal.LatencyMode{MinInterval: -1}); err == nil {
		t.Error("a negative interval")
	}
	if err := s.SetLatencyMode(hal.LatencyMode{}); err != nil {
		t.Error(err)
	}
	if frame, err := s.BeginLatencyFrame(); frame != 0 || err != nil {
		t.Errorf("frame %d, %v without a mode", frame, err)
	}
	s.MarkLatency(hal.LatencySimulationStart)
	if _, ok := s.LatencyReport(0); ok {
		t.Error("a report without a mode")
	}
}
