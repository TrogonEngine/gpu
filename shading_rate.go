package wgpu

import "github.com/trogonengine/gpu/internal/nativefeature"

// ShadingRate is how many pixels one run of the fragment shader colors.
// Coverage and depth keep the full resolution, so edges stay sharp.
//
// Two rates apply to a pixel: the one of the draw
// (RenderPassEncoder.SetShadingRate) and the one of its tile, from the texture
// in RenderPassDescriptor.ShadingRate. The coarser one counts on each axis.
// The device goes back to a finer rate where it has to: when the shader writes
// depth or runs once per sample, and for blocks it does not support.
//
// It needs FeatureVariableRateShading.
type ShadingRate uint8

// The rates, by the width and height of the block. The numbers are also what a
// shading rate texture holds.
const (
	ShadingRate1x1 ShadingRate = 0
	ShadingRate1x2 ShadingRate = 1
	ShadingRate2x1 ShadingRate = 4
	ShadingRate2x2 ShadingRate = 5
	ShadingRate2x4 ShadingRate = 6
	ShadingRate4x2 ShadingRate = 9
	ShadingRate4x4 ShadingRate = 10
)

// ShadingRateFixed added to a rate makes the draw keep it: the texture of the
// pass does not count. A shader that discards needs it, or it cuts out whole
// blocks.
const ShadingRateFixed ShadingRate = 0x80

// TextureUsageShadingRate lets a render pass read its shading rates from the
// texture, which must be R8Uint with one mip level, layer and sample. A shader
// fills it as a render target. It needs FeatureVariableRateShading.
const TextureUsageShadingRate = nativefeature.TextureUsageShadingRate
