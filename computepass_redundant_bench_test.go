//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// BenchmarkComputePassRedundantState records one compute pass of 100
// dispatches on the noop backend where every dispatch sets the same pipeline
// and bind group again, as a renderer that does not cache pass state does,
// then finishes and discards the command buffer.
func BenchmarkComputePassRedundantState(b *testing.B) {
	b.ReportAllocs()

	dev := newNoopComputeDevice(b)

	shader, err := dev.CreateShaderModule(&ShaderModuleDescriptor{WGSL: `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { out[id.x] = id.x; }`})
	if err != nil {
		b.Fatalf("CreateShaderModule: %v", err)
	}
	defer shader.Release()

	bgl, err := dev.CreateBindGroupLayout(&BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding:    0,
			Visibility: gputypes.ShaderStageCompute,
			Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
		}},
	})
	if err != nil {
		b.Fatalf("CreateBindGroupLayout: %v", err)
	}
	defer bgl.Release()

	layout, err := dev.CreatePipelineLayout(&PipelineLayoutDescriptor{BindGroupLayouts: []*BindGroupLayout{bgl}})
	if err != nil {
		b.Fatalf("CreatePipelineLayout: %v", err)
	}
	defer layout.Release()

	pipeline, err := dev.CreateComputePipeline(&ComputePipelineDescriptor{Layout: layout, Module: shader, EntryPoint: "main"})
	if err != nil {
		b.Fatalf("CreateComputePipeline: %v", err)
	}
	defer pipeline.Release()

	storage, err := dev.CreateBuffer(&BufferDescriptor{Size: 256, Usage: gputypes.BufferUsageStorage})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	defer storage.Release()

	group, err := dev.CreateBindGroup(&BindGroupDescriptor{
		Layout:  bgl,
		Entries: []BindGroupEntry{{Binding: 0, Buffer: storage, Size: 256}},
	})
	if err != nil {
		b.Fatalf("CreateBindGroup: %v", err)
	}
	defer group.Release()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := dev.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			b.Fatalf("BeginComputePass: %v", err)
		}
		for range benchDispatchesPerPass {
			pass.SetPipeline(pipeline)
			pass.SetBindGroup(0, group, nil)
			pass.Dispatch(1, 1, 1)
		}
		if err := pass.End(); err != nil {
			b.Fatalf("End: %v", err)
		}
		cmd, err := enc.Finish()
		if err != nil {
			b.Fatalf("Finish: %v", err)
		}
		cmd.Release()
	}
}
