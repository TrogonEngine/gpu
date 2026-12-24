//go:build js && wasm

package wgpu

import "errors"

// SetLatencyMode fails for any mode but the zero one: no browser has
// FeatureLowLatency.
func (s *Surface) SetLatencyMode(mode LatencyMode) error {
	if mode == (LatencyMode{}) {
		return nil
	}
	return errors.New("wgpu: SetLatencyMode is not supported on the browser backend")
}

// BeginLatencyFrame returns zero at once.
func (s *Surface) BeginLatencyFrame() (uint64, error) { return 0, nil }

// MarkLatency does nothing.
func (s *Surface) MarkLatency(LatencyMarker) {}

// LatencyReport returns no report.
func (s *Surface) LatencyReport(uint64) (LatencyReport, bool) { return LatencyReport{}, false }

// SealTexture does nothing: the browser presents.
func (s *Surface) SealTexture() {}
