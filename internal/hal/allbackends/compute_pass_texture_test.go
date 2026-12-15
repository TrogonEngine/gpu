// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
)

// loadTexelWGSL copies texel (1, 1) of a sampled texture into a storage
// buffer, packed as RGBA8.
const loadTexelWGSL = `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn main() {
    out[0] = pack4x8unorm(textureLoad(src, vec2<i32>(1, 1), 0));
}
`

// TestComputePassStorageWriteThenLoad writes a storage texture with one
// dispatch and loads it as a sampled texture with the next, in the same
// compute pass. Core records the image barrier between the two, a layout
// transition from GENERAL to SHADER_READ_ONLY_OPTIMAL on Vulkan, which a
// backend that batches the pass's calls (the Vulkan HAL with
// synchronization2) records in place, between the dispatches.
func TestComputePassStorageWriteThenLoad(t *testing.T) {
	forEachBackendAdapter(t, gputypes.DownlevelFlagsComputeShaders, func(t *testing.T, _ overrideBackend, device *wgpu.Device) {
		_, view := newUsageTexture(t, device, wgpu.TextureUsageStorageBinding|wgpu.TextureUsageTextureBinding)
		out := newPublicBuffer(t, device, 4, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
		staging := newPublicBuffer(t, device, 4, wgpu.BufferUsageCopyDst|wgpu.BufferUsageMapRead)

		writeBGL := newBindGroupLayout(t, device, gputypes.BindGroupLayoutEntry{
			Binding:    0,
			Visibility: wgpu.ShaderStageCompute,
			StorageTexture: &gputypes.StorageTextureBindingLayout{
				Access:        gputypes.StorageTextureAccessWriteOnly,
				Format:        gputypes.TextureFormatRGBA8Unorm,
				ViewDimension: gputypes.TextureViewDimension2D,
			},
		})
		write := newComputePipeline(t, device, storageWriteWGSL, writeBGL)
		writeGroup := newBindGroup(t, device, writeBGL, wgpu.BindGroupEntry{Binding: 0, TextureView: view})

		loadBGL := newBindGroupLayout(t, device,
			gputypes.BindGroupLayoutEntry{
				Binding:    0,
				Visibility: wgpu.ShaderStageCompute,
				Texture: &gputypes.TextureBindingLayout{
					SampleType:    gputypes.TextureSampleTypeFloat,
					ViewDimension: gputypes.TextureViewDimension2D,
				},
			},
			gputypes.BindGroupLayoutEntry{
				Binding:    1,
				Visibility: wgpu.ShaderStageCompute,
				Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
			})
		load := newComputePipeline(t, device, loadTexelWGSL, loadBGL)
		loadGroup := newBindGroup(t, device, loadBGL,
			wgpu.BindGroupEntry{Binding: 0, TextureView: view},
			wgpu.BindGroupEntry{Binding: 1, Buffer: out, Size: 4})

		enc := newEncoder(t, device)
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(write)
		pass.SetBindGroup(0, writeGroup, nil)
		pass.Dispatch(1, 1, 1)
		pass.SetPipeline(load)
		pass.SetBindGroup(0, loadGroup, nil)
		pass.Dispatch(1, 1, 1)
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		enc.CopyBufferToBuffer(out, 0, staging, 0, 4)
		submit(t, device, enc)

		// Green, opaque: bytes 0, 255, 0, 255.
		if got, want := readPublicBuffer(t, staging, 1)[0], uint32(0xFF00FF00); got != want {
			t.Fatalf("texel (1, 1) = %#08x, want %#08x", got, want)
		}
	})
}
