// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package shader

import (
	"slices"
	"strings"
	"testing"
)

// parallelDispatches are compute shaders whose storage contents
// TestDispatchWorkersMatchSerial compares between one goroutine and several:
// each has no data race between workgroups (WGSL "Memory Model"), so their
// results are defined whatever order the workgroups run in.
var parallelDispatches = []struct {
	name   string
	wgsl   string
	groups [3]uint32
	words  []int // the length of each buffer, @binding(i)
}{
	{
		name: "in-place update",
		wgsl: `
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = g.x;
    data[i] = data[i] * 2654435761u + i + li;
}`,
		groups: [3]uint32{16, 1, 1},
		words:  []int{1024},
	},
	{
		name: "workgroup reduction with barriers",
		wgsl: `
var<workgroup> partial: array<u32, 32>;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    partial[li] = (w.x + 1u) * (li + 3u);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (li < s) {
            partial[li] = partial[li] + partial[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        out[w.x] = partial[0];
    }
}`,
		groups: [3]uint32{23, 1, 1},
		words:  []int{23},
	},
	{
		name: "three-dimensional ids",
		wgsl: `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(4, 2, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>,
        @builtin(num_workgroups) n: vec3<u32>) {
    let width = n.x * 4u;
    let height = n.y * 2u;
    let i = g.z * width * height + g.y * width + g.x;
    out[i] = (w.z << 16u) | (w.y << 8u) | w.x;
}`,
		groups: [3]uint32{3, 5, 7},
		words:  []int{3 * 4 * 5 * 2 * 7},
	},
	{
		name: "atomics",
		wgsl: `
@group(0) @binding(0) var<storage, read_write> sums: array<atomic<u32>, 4>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    atomicAdd(&sums[0], g.x);
    atomicMax(&sums[1], g.x * 7u % 101u);
    atomicOr(&sums[2], 1u << (g.x % 32u));
    atomicSub(&sums[3], 1u);
}`,
		groups: [3]uint32{40, 1, 1},
		words:  []int{4},
	},
	{
		name: "math loop and two buffers",
		wgsl: `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    var x = src[g.x];
    for (var k = 0u; k < 50u; k = k + 1u) {
        x = sin(x) * 1.5 + cos(x * 0.5);
    }
    dst[g.x] = x;
}`,
		groups: [3]uint32{9, 1, 1},
		words:  []int{9 * 64, 9 * 64},
	},
}

// TestDispatchWorkersMatchSerial runs each of parallelDispatches on one
// goroutine and on 3, 4 and 7, with no minimum of invocations per goroutine,
// and requires the same buffer contents.
func TestDispatchWorkersMatchSerial(t *testing.T) {
	oldWorkers, oldMin := computeWorkers, minWorkerInvocations
	defer func() { computeWorkers, minWorkerInvocations = oldWorkers, oldMin }()
	for _, d := range parallelDispatches {
		t.Run(d.name, func(t *testing.T) {
			m := compileNaga(t, d.wgsl)
			run := func(workers int) [][]uint32 {
				computeWorkers, minWorkerInvocations = func() int { return workers }, 0
				bufs := make([][]uint32, len(d.words))
				for i, n := range d.words {
					bufs[i] = make([]uint32, n)
					for j := range bufs[i] {
						bufs[i][j] = uint32(j*j + i) // as f32 bits: small finite floats
					}
				}
				dispatchWords(t, m, d.groups, bufs...)
				return bufs
			}
			want := run(1)
			for _, workers := range []int{3, 4, 7} {
				got := run(workers)
				for i := range want {
					if !slices.Equal(got[i], want[i]) {
						t.Errorf("%d goroutines: buffer %d differs from one goroutine's", workers, i)
					}
				}
			}
		})
	}
}

// TestDispatchWorkersReportFirstError checks that a dispatch on several
// goroutines fails with the error of the first failing workgroup in
// dispatch order, as on one.
func TestDispatchWorkersReportFirstError(t *testing.T) {
	oldWorkers, oldMin := computeWorkers, minWorkerInvocations
	defer func() { computeWorkers, minWorkerInvocations = oldWorkers, oldMin }()
	// Workgroups 5 and up loop for ever, which the interpreter's iteration
	// limit turns into an error. Each invocation writes its own word: a
	// write by two workgroups would be a data race.
	m := compileNaga(t, `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(2)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = w.x * 2u + li;
    loop {
        if (w.x < 5u) { break; }
        out[i] = out[i] + 1u;
    }
    out[i] = w.x + 1u;
}`)
	errs := make([]error, 0, 2)
	for _, workers := range []int{1, 4} {
		computeWorkers, minWorkerInvocations = func() int { return workers }, 0
		ctx := &ExecutionContext{Buffers: map[BindingKey][]byte{{Group: 0, Binding: 0}: make([]byte, 4*24)}}
		errs = append(errs, m.DispatchCompute("main", ctx, 12, 1, 1))
	}
	if errs[0] == nil || errs[1] == nil {
		t.Fatalf("errors = %v, want both dispatches to fail", errs)
	}
	if !strings.Contains(errs[0].Error(), "workgroup (5,0,0)") || errs[0].Error() != errs[1].Error() {
		t.Errorf("4 goroutines: %v; one: %v; want the error of workgroup (5,0,0) from both", errs[1], errs[0])
	}
}
