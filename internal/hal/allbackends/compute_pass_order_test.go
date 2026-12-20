// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm)

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
)

// stepShader replaces every word of the bound buffer with word*mul + add.
const stepShader = `
override mul: u32 = 1u;
override add: u32 = 0u;
@group(0) @binding(0) var<storage, read_write> d: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&d)) {
        d[gid.x] = d[gid.x] * mul + add;
    }
}
`

// argsShader alternates between one and zero workgroups at the same offset.
const argsShader = `
@group(0) @binding(0) var<storage, read_write> a: array<u32>;

@compute @workgroup_size(1)
fn main() {
    a[0] = 1u - a[0];
    a[1] = 1u;
    a[2] = 1u;
}
`

// TestComputePassDispatchOrder records many dependent dispatches in one
// compute pass and checks the result, which is only right if every dispatch
// sees the one before it: "add one" and "double" alternate, so a dispatch
// that reads a stale value gives a different number. The pass also writes
// the arguments of an indirect dispatch with a compute shader and then
// dispatches from them, which needs the barrier core records between two
// dispatches in the middle of the pass, and ends with a copy in the same
// command buffer. A backend that records the pass's calls and makes them
// later (the Vulkan HAL with synchronization2) must keep every one of them in
// order.
func TestComputePassDispatchOrder(t *testing.T) {
	forEachOverrideBackend(t, gputypes.DownlevelFlagsComputeShaders|gputypes.DownlevelFlagsIndirectExecution, func(t *testing.T, device *wgpu.Device) {
		const words, pairs = 64, 12
		size := uint64(words * 4)
		data := newPublicBuffer(t, device, size, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
		args := newPublicBuffer(t, device, 16, wgpu.BufferUsageStorage|wgpu.BufferUsageIndirect|wgpu.BufferUsageCopyDst)
		staging := newPublicBuffer(t, device, size, wgpu.BufferUsageCopyDst|wgpu.BufferUsageMapRead)
		if err := device.Queue().WriteBuffer(args, 0, make([]byte, 16)); err != nil {
			t.Fatalf("WriteBuffer: %v", err)
		}
		if err := device.Queue().WriteBuffer(data, 0, make([]byte, size)); err != nil {
			t.Fatalf("WriteBuffer: %v", err)
		}

		bindTo := func(bgl *wgpu.BindGroupLayout, buf *wgpu.Buffer, size uint64) *wgpu.BindGroup {
			bg, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{
				Label: "order", Layout: bgl,
				Entries: []wgpu.BindGroupEntry{{Binding: 0, Buffer: buf, Size: size}},
			})
			if err != nil {
				t.Fatalf("CreateBindGroup: %v", err)
			}
			t.Cleanup(bg.Release)
			return bg
		}
		addBGL, addOne, err := newPublicComputePipeline(t, device, stepShader, map[string]float64{"add": 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		dblBGL, double, err := newPublicComputePipeline(t, device, stepShader, map[string]float64{"mul": 2}, 1)
		if err != nil {
			t.Fatal(err)
		}
		argsBGL, writeArgs, err := newPublicComputePipeline(t, device, argsShader, nil, 1)
		if err != nil {
			t.Fatal(err)
		}
		addBG, dblBG, argsBG := bindTo(addBGL, data, size), bindTo(dblBGL, data, size), bindTo(argsBGL, args, 16)

		submitCopy(t, device, func(enc *wgpu.CommandEncoder) {
			pass, err := enc.BeginComputePass(nil)
			if err != nil {
				t.Fatalf("BeginComputePass: %v", err)
			}
			for range pairs {
				pass.SetPipeline(addOne)
				pass.SetBindGroup(0, addBG, nil)
				pass.Dispatch(1, 1, 1)
				pass.SetPipeline(double)
				pass.SetBindGroup(0, dblBG, nil)
				pass.Dispatch(1, 1, 1)
			}
			// Reusing a cached argument value or moving validation past
			// the next GPU write changes which additions get doubled.
			for range 3 {
				pass.SetPipeline(writeArgs)
				pass.SetBindGroup(0, argsBG, nil)
				pass.Dispatch(1, 1, 1)
				pass.SetPipeline(addOne)
				pass.SetBindGroup(0, addBG, nil)
				pass.DispatchIndirect(args, 0)
				pass.SetPipeline(double)
				pass.SetBindGroup(0, dblBG, nil)
				pass.Dispatch(1, 1, 1)
			}
			if err := pass.End(); err != nil {
				t.Fatalf("End: %v", err)
			}
			enc.CopyBufferToBuffer(data, 0, staging, 0, size)
		})

		// x -> 2(x+1) twelve times from 0, followed by x -> 2(x + args.x) for 1, 0, 1.
		const start = 1<<(pairs+1) - 2
		const want = ((start+1)*2*2 + 1) * 2
		for i, w := range readPublicBuffer(t, staging, words) {
			if w != want {
				t.Fatalf("word %d = %d, want %d", i, w, want)
			}
		}
	})
}
