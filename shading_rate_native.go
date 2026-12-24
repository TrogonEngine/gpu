//go:build !(js && wasm)

package wgpu

// SetShadingRate sets the rate of the draws that follow. A pass begins with
// ShadingRate1x1. Without FeatureVariableRateShading it makes the encoder
// report an error in Finish.
func (p *RenderPassEncoder) SetShadingRate(rate ShadingRate) {
	p.impl.SetShadingRate(uint8(rate))
}

// ShadingRateTileSize returns the width and height in pixels of what one texel
// of a shading rate texture covers, or zeros without
// FeatureVariableRateShading. The texture has to cover the whole render pass.
func (d *Device) ShadingRateTileSize() (width, height uint32) {
	return d.impl.ShadingRateTileSize()
}
