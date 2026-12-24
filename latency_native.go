//go:build !(js && wasm)

package wgpu

import "github.com/trogonengine/gpu/internal/hal"

// SetLatencyMode chooses how the surface paces its frames. The surface keeps
// the mode when it is configured again. Call it between two frames, when no
// texture of the surface is acquired. An active mode needs FeatureLowLatency.
func (s *Surface) SetLatencyMode(mode LatencyMode) error {
	if s == nil {
		return ErrReleased
	}
	return s.impl.SetLatencyMode(hal.LatencyMode(mode))
}

// BeginLatencyFrame waits until the driver wants the next frame begun, and
// returns its number. Call it once per frame, before reading input. It returns
// zero at once on a surface without a latency mode, and the same number at once
// when the last frame has acquired no texture.
//
// An error means that the driver did not answer in time. The frame can go on,
// and the surface no longer waits until its mode or configuration changes.
func (s *Surface) BeginLatencyFrame() (uint64, error) {
	if s == nil {
		return 0, ErrReleased
	}
	return s.impl.BeginLatencyFrame()
}

// SealTexture says that the acquired texture is finished: no later submission
// draws to it, and Present does not wait for one. Another goroutine can then
// present it while this one submits the next frame. Without it, Present waits
// for everything submitted since GetCurrentTexture. It does nothing on backends
// where Present waits for less anyway.
func (s *Surface) SealTexture() {
	if s != nil {
		s.impl.SealTexture()
	}
}

// MarkLatency tells the driver that the current frame has reached a marker. It
// does nothing on a surface without a latency mode.
func (s *Surface) MarkLatency(marker LatencyMarker) {
	if s != nil {
		s.impl.MarkLatency(hal.LatencyMarker(marker))
	}
}

// LatencyReport returns the oldest report of a frame later than after, and
// false when the GPU has finished none. The driver keeps the last 64 frames, so
// a loop that asks once per frame, with the last number it got, sees them all.
func (s *Surface) LatencyReport(after uint64) (LatencyReport, bool) {
	if s == nil {
		return LatencyReport{}, false
	}
	report, ok := s.impl.LatencyReport(after)
	return LatencyReport(report), ok
}
