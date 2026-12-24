//go:build !(js && wasm)

package hal

// ShadingRateDevice is a Device opened with nativefeature.VariableRateShading.
type ShadingRateDevice interface {
	// ShadingRateTileSize returns the pixels that a texel of a shading rate
	// texture covers, or zeros without the feature.
	ShadingRateTileSize() (width, height uint32)
}

// ShadingRateFixed marks the rate of a draw that the texture does not change.
const ShadingRateFixed = 0x80

// ShadingRateEncoder is a RenderPassEncoder of a ShadingRateDevice.
type ShadingRateEncoder interface {
	// SetShadingRate sets the rate of the draws that follow: the logarithm of
	// the block's width times four, plus that of its height. Core has checked
	// that it is one of the seven rates, with or without ShadingRateFixed.
	SetShadingRate(rate uint8)
}
