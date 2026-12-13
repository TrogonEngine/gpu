//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
)

// BenchmarkSubmitWithTransition measures one compute frame through the public
// API on the noop backend in which the device tracker reports a transition at
// Submit: a WriteBuffer into the first bound buffer (its state moves from
// COPY_DST to STORAGE), then a compute pass that binds bindGroups groups, each
// with its own storage buffer, and dispatches once per group, Finish and
// Submit. Work at Submit that grows with every resource the command buffer
// uses, rather than with the resources that have a transition, shows up as a
// gap between the variants.
func BenchmarkSubmitWithTransition(b *testing.B) {
	for _, groups := range []int{4, 64} {
		b.Run(fmt.Sprintf("bindGroups=%d", groups), func(b *testing.B) {
			benchmarkSubmitWithTransition(b, groups)
		})
	}
}

func benchmarkSubmitWithTransition(b *testing.B, groups int) {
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

	buffers := make([]*Buffer, groups)
	bindGroups := make([]*BindGroup, groups)
	for i := range buffers {
		buffers[i], err = dev.CreateBuffer(&BufferDescriptor{
			Size:  256,
			Usage: gputypes.BufferUsageStorage | gputypes.BufferUsageCopyDst,
		})
		if err != nil {
			b.Fatalf("CreateBuffer(%d): %v", i, err)
		}
		bindGroups[i], err = dev.CreateBindGroup(&BindGroupDescriptor{
			Layout:  bgl,
			Entries: []BindGroupEntry{{Binding: 0, Buffer: buffers[i], Size: 256}},
		})
		if err != nil {
			b.Fatalf("CreateBindGroup(%d): %v", i, err)
		}
	}
	defer func() {
		for i := range buffers {
			bindGroups[i].Release()
			buffers[i].Release()
		}
	}()

	queue := dev.Queue()
	data := make([]byte, 16)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := queue.WriteBuffer(buffers[0], 0, data); err != nil {
			b.Fatalf("WriteBuffer: %v", err)
		}
		enc, err := dev.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			b.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(pipeline)
		for _, group := range bindGroups {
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
		index, err := queue.Submit(cmd)
		if err != nil {
			b.Fatalf("Submit: %v", err)
		}
		benchComputeIndex = index
	}
}
