//go:build !(js && wasm)

package surface

import (
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
)

// SetLatencyMode chooses how the surface paces its frames.
func (s *Surface) SetLatencyMode(mode hal.LatencyMode) error {
	if s == nil || s.released || s.core == nil {
		return core.ErrReleased
	}
	return s.core.SetLatencyMode(mode)
}

// BeginLatencyFrame waits for the driver and returns the number of the frame,
// or zero on a surface that is in no latency mode.
func (s *Surface) BeginLatencyFrame() (uint64, error) {
	if raw := s.latency(); raw != nil {
		return raw.BeginLatencyFrame()
	}
	return 0, nil
}

// MarkLatency records a moment of the current frame.
func (s *Surface) MarkLatency(marker hal.LatencyMarker) {
	if raw := s.latency(); raw != nil {
		raw.MarkLatency(marker)
	}
}

// LatencyReport returns the oldest report of a frame after the given one.
func (s *Surface) LatencyReport(after uint64) (hal.LatencyReport, bool) {
	if raw := s.latency(); raw != nil {
		return raw.LatencyReport(after)
	}
	return hal.LatencyReport{}, false
}

// SealTexture says that the acquired texture is finished.
func (s *Surface) SealTexture() {
	if s != nil && !s.released && s.core != nil {
		s.core.SealTexture()
	}
}

func (s *Surface) latency() hal.LatencySurface {
	if s == nil || s.released || s.core == nil {
		return nil
	}
	return s.core.Latency()
}
