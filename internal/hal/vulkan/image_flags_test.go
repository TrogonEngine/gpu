//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// TestImageCreateFlagsCubeCompatible checks that only a texture WebGPU can
// view as a cube is created cube compatible: Vulkan refuses the flag on an
// image whose layers are not square or that has fewer than 6 layers or more
// than one sample.
func TestImageCreateFlagsCubeCompatible(t *testing.T) {
	cube := vk.ImageCreateFlags(vk.ImageCreateCubeCompatibleBit)
	for _, tc := range []struct {
		name    string
		w, h    uint32
		layers  uint32
		samples uint32
		dim     gputypes.TextureDimension
		want    bool
	}{
		{"square, 6 layers", 8, 8, 6, 1, gputypes.TextureDimension2D, true},
		{"square, 12 layers", 8, 8, 12, 1, gputypes.TextureDimension2D, true},
		{"square, 7 layers", 8, 8, 7, 1, gputypes.TextureDimension2D, true},
		{"square, 5 layers", 8, 8, 5, 1, gputypes.TextureDimension2D, false},
		{"8x4, 6 layers", 8, 4, 6, 1, gputypes.TextureDimension2D, false},
		{"8x4, 12 layers", 8, 4, 12, 1, gputypes.TextureDimension2D, false},
		{"square, 6 layers, 4 samples", 8, 8, 6, 4, gputypes.TextureDimension2D, false},
		{"3D 8x8x6", 8, 8, 1, 1, gputypes.TextureDimension3D, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			desc := &hal.TextureDescriptor{
				Size:      hal.Extent3D{Width: tc.w, Height: tc.h, DepthOrArrayLayers: tc.layers},
				Dimension: tc.dim,
			}
			got := imageCreateFlags(desc, tc.layers, tc.samples, true)&cube != 0
			if got != tc.want {
				t.Errorf("cube compatible = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestImageCreateFlagsOther keeps the 2D-array compatibility of 3D render
// targets and the mutable format of textures with view formats.
func TestImageCreateFlagsOther(t *testing.T) {
	target3D := &hal.TextureDescriptor{
		Size:      hal.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 4},
		Dimension: gputypes.TextureDimension3D,
		Usage:     gputypes.TextureUsageRenderAttachment,
	}
	arrayCompat := vk.ImageCreateFlags(vk.ImageCreate2dArrayCompatibleBit)
	if imageCreateFlags(target3D, 1, 1, true)&arrayCompat == 0 {
		t.Error("3D render target without 2D-array compatibility")
	}
	if imageCreateFlags(target3D, 1, 1, false)&arrayCompat != 0 {
		t.Error("2D-array compatibility without device support")
	}
	withViews := &hal.TextureDescriptor{
		Size:        hal.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 1},
		Dimension:   gputypes.TextureDimension2D,
		ViewFormats: []gputypes.TextureFormat{gputypes.TextureFormatRGBA8UnormSrgb},
	}
	if imageCreateFlags(withViews, 1, 1, true)&vk.ImageCreateFlags(vk.ImageCreateMutableFormatBit) == 0 {
		t.Error("view formats without a mutable format")
	}
}
