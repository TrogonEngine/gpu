//go:build js && wasm

package wgpu

// SetShadingRate does nothing: no browser has FeatureVariableRateShading.
func (p *RenderPassEncoder) SetShadingRate(ShadingRate) {}

// ShadingRateTileSize returns zeros: no browser has
// FeatureVariableRateShading.
func (d *Device) ShadingRateTileSize() (width, height uint32) { return 0, 0 }
