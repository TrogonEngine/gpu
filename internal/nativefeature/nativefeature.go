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
)

// All is every feature of this package.
const All = gputypes.Features(BindlessTextures | AsyncCompute)

// Name returns the name of f, whichever package defines it.
func Name(f gputypes.Feature) string {
	switch f {
	case BindlessTextures:
		return "BindlessTextures"
	case AsyncCompute:
		return "AsyncCompute"
	}
	return f.String()
}
