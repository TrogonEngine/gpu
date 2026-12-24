//go:build !(js && wasm)

package core

import (
	"errors"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/nativefeature"
)

// SetLatencyMode hands the mode to the backend. The surface keeps it when it
// is configured again.
func (s *Surface) SetLatencyMode(mode hal.LatencyMode) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == SurfaceStateAcquired {
		return ErrSurfaceConfigureWhileAcquired
	}
	raw, ok := s.raw.(hal.LatencySurface)
	switch {
	case ok:
	case mode.Active():
		return NewFeatureError("SetLatencyMode", nativefeature.Name(nativefeature.LowLatency))
	default:
		return nil
	}
	err := raw.SetLatencyMode(mode)
	if errors.Is(err, hal.ErrLatencyUnsupported) {
		return NewFeatureError("SetLatencyMode", nativefeature.Name(nativefeature.LowLatency))
	}
	return err
}

// SealTexture takes the acquired texture out of the submissions that follow.
func (s *Surface) SealTexture() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if raw, ok := s.raw.(hal.SealingSurface); ok && s.state == SurfaceStateAcquired {
		raw.SealTexture()
	}
}

// Latency returns the latency side of the backend's surface, or nil when it
// has none.
func (s *Surface) Latency() hal.LatencySurface {
	raw, _ := s.RawSurface().(hal.LatencySurface)
	return raw
}
