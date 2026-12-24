// SPDX-License-Identifier: MIT

// Package nativefeature names the optional device features this module has
// and gputypes does not.
//
// gputypes belongs to the upstream project, which hands out its feature bits
// from the bottom of a uint64. These take bits from the top, so the two lists
// can both grow without meeting. TestBitsAreFree fails if they ever do.
package nativefeature

import "github.com/gogpu/gputypes"

const (
	// BindlessTextures lets a bind group layout declare an array of sampled
	// textures that a shader indexes with any value (WGSL binding_array).
	BindlessTextures gputypes.Feature = 1 << 63
	// AsyncCompute gives a device a second queue, which runs compute work
	// beside the first one.
	AsyncCompute gputypes.Feature = 1 << 62
	// VariableRateShading runs the fragment shader once for a block of up to
	// 4x4 pixels, per draw and per tile of the screen.
	VariableRateShading gputypes.Feature = 1 << 61
)

// TextureUsageShadingRate lets a texture hold the shading rate of each tile of
// a render pass. It needs VariableRateShading.
const TextureUsageShadingRate gputypes.TextureUsage = 1 << 63

// UnknownTextureUsage reports whether usage has a bit that neither gputypes
// nor this package names.
func UnknownTextureUsage(usage gputypes.TextureUsage) bool {
	return (usage &^ TextureUsageShadingRate).ContainsUnknownBits()
}

// All is every feature of this package.
const All = gputypes.Features(BindlessTextures | AsyncCompute | VariableRateShading)

// Name returns the name of f, whichever package defines it.
func Name(f gputypes.Feature) string {
	switch f {
	case BindlessTextures:
		return "BindlessTextures"
	case AsyncCompute:
		return "AsyncCompute"
	case VariableRateShading:
		return "VariableRateShading"
	}
	return f.String()
}
