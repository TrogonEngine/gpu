// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
)

const releaseChildrenShader = `
@group(0) @binding(0) var<storage, read_write> data: array<u32, 4>;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

@compute @workgroup_size(1)
fn cs_main() {
    data[0] = u32(textureSampleLevel(tex, smp, vec2<f32>(0.5), 0.0).r * 255.0);
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u), f32(i >> 1u), 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
`

// TestDeviceReleasedBeforeChildren releases a device while the application
// still holds one object of every kind, after a submission used them, and
// only then releases those objects. WebGPU allows that order; Vulkan requires
// every child destroyed before vkDestroyDevice, and the validation layer
// reports VUID-vkDestroyDevice-device-05137 for each one left
// (gogpu/wgpu#473). The children's Release after the device's must neither
// crash nor reach the driver.
func TestDeviceReleasedBeforeChildren(t *testing.T) {
	forEachDynamicOffsetDevice(t, gputypes.DownlevelFlagsComputeShaders, func(t *testing.T, _ overrideBackend, device *wgpu.Device) {
		var release []func()
		keep := func(f func()) { release = append(release, f) }
		must := func(what string, err error) {
			t.Helper()
			if err != nil {
				t.Fatalf("%s: %v", what, err)
			}
		}

		buffer, err := device.CreateBuffer(&wgpu.BufferDescriptor{Label: "children", Size: 16,
			Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst})
		must("CreateBuffer", err)
		keep(buffer.Release)
		texture, err := device.CreateTexture(&wgpu.TextureDescriptor{Label: "children",
			Size:          wgpu.Extent3D{Width: 4, Height: 4, DepthOrArrayLayers: 1},
			MipLevelCount: 1, SampleCount: 1, Dimension: gputypes.TextureDimension2D,
			Format: gputypes.TextureFormatRGBA8Unorm,
			Usage:  wgpu.TextureUsageTextureBinding | wgpu.TextureUsageRenderAttachment})
		must("CreateTexture", err)
		keep(texture.Release)
		view, err := device.CreateTextureView(texture, nil)
		must("CreateTextureView", err)
		keep(view.Release)
		sampler, err := device.CreateSampler(&wgpu.SamplerDescriptor{Label: "children"})
		must("CreateSampler", err)
		keep(sampler.Release)
		module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{Label: "children", WGSL: releaseChildrenShader})
		must("CreateShaderModule", err)
		keep(module.Release)
		bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "children",
			Entries: []gputypes.BindGroupLayoutEntry{
				{Binding: 0, Visibility: wgpu.ShaderStageCompute,
					Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
				{Binding: 1, Visibility: wgpu.ShaderStageCompute,
					Texture: &gputypes.TextureBindingLayout{SampleType: gputypes.TextureSampleTypeFloat,
						ViewDimension: gputypes.TextureViewDimension2D}},
				{Binding: 2, Visibility: wgpu.ShaderStageCompute,
					Sampler: &gputypes.SamplerBindingLayout{Type: gputypes.SamplerBindingTypeFiltering}},
			}})
		must("CreateBindGroupLayout", err)
		keep(bgl.Release)
		layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: "children",
			BindGroupLayouts: []*wgpu.BindGroupLayout{bgl}})
		must("CreatePipelineLayout", err)
		keep(layout.Release)
		empty, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: "children-empty"})
		must("CreatePipelineLayout", err)
		keep(empty.Release)
		group, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{Label: "children", Layout: bgl,
			Entries: []wgpu.BindGroupEntry{
				{Binding: 0, Buffer: buffer, Size: 16},
				{Binding: 1, TextureView: view},
				{Binding: 2, Sampler: sampler},
			}})
		must("CreateBindGroup", err)
		keep(group.Release)
		compute, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{Label: "children",
			Layout: layout, Module: module, EntryPoint: "cs_main"})
		must("CreateComputePipeline", err)
		keep(compute.Release)
		target, err := device.CreateTexture(&wgpu.TextureDescriptor{Label: "children-target",
			Size:          wgpu.Extent3D{Width: 4, Height: 4, DepthOrArrayLayers: 1},
			MipLevelCount: 1, SampleCount: 1, Dimension: gputypes.TextureDimension2D,
			Format: gputypes.TextureFormatRGBA8Unorm, Usage: wgpu.TextureUsageRenderAttachment})
		must("CreateTexture", err)
		keep(target.Release)
		targetView, err := device.CreateTextureView(target, nil)
		must("CreateTextureView", err)
		keep(targetView.Release)
		render, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{Label: "children",
			Layout: empty,
			Vertex: wgpu.VertexState{Module: module, EntryPoint: "vs_main"},
			Fragment: &wgpu.FragmentState{Module: module, EntryPoint: "fs_main",
				Targets: []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
		})
		must("CreateRenderPipeline", err)
		keep(render.Release)
		// The software backend has no query sets.
		if querySet, err := device.CreateQuerySet(&wgpu.QuerySetDescriptor{Label: "children", Type: wgpu.QueryTypeOcclusion, Count: 1}); err == nil {
			keep(querySet.Release)
		} else {
			t.Logf("no query set: %v", err)
		}

		encoder, err := device.CreateCommandEncoder(nil)
		must("CreateCommandEncoder", err)
		rp, err := encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
			ColorAttachments: []wgpu.RenderPassColorAttachment{{View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}},
		})
		must("BeginRenderPass", err)
		must("End", rp.End())
		cp, err := encoder.BeginComputePass(nil)
		must("BeginComputePass", err)
		cp.SetPipeline(compute)
		cp.SetBindGroup(0, group, nil)
		cp.Dispatch(1, 1, 1)
		must("End", cp.End())
		rp, err = encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
			ColorAttachments: []wgpu.RenderPassColorAttachment{{View: targetView, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}},
		})
		must("BeginRenderPass", err)
		rp.SetPipeline(render)
		rp.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		must("End", rp.End())
		commands, err := encoder.Finish()
		must("Finish", err)
		_, err = device.Queue().Submit(commands)
		must("Submit", err)

		device.Release()
		for i := len(release) - 1; i >= 0; i-- {
			release[i]()
		}
	})
}
