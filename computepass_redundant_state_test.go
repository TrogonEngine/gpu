//go:build !(js && wasm)

package wgpu

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// TestComputePassSetPipelineRepeated checks that setting the compute
// same two pipelines repeatedly retains each once, including when switching
// back, and that those references suffice through submission.
func TestComputePassSetPipelineRepeated(t *testing.T) {
	dev := newNoopComputeDevice(t)
	shader, err := dev.CreateShaderModule(&ShaderModuleDescriptor{WGSL: `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { out[id.x] = id.x; }`})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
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
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	defer bgl.Release()
	layout, err := dev.CreatePipelineLayout(&PipelineLayoutDescriptor{BindGroupLayouts: []*BindGroupLayout{bgl}})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	defer layout.Release()
	var pipelines [2]*ComputePipeline
	for i := range pipelines {
		pipelines[i], err = dev.CreateComputePipeline(&ComputePipelineDescriptor{Layout: layout, Module: shader, EntryPoint: "main"})
		if err != nil {
			t.Fatalf("CreateComputePipeline: %v", err)
		}
		t.Cleanup(pipelines[i].Release)
	}
	storage, err := dev.CreateBuffer(&BufferDescriptor{Size: 256, Usage: gputypes.BufferUsageStorage})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	defer storage.Release()
	group, err := dev.CreateBindGroup(&BindGroupDescriptor{
		Layout:  bgl,
		Entries: []BindGroupEntry{{Binding: 0, Buffer: storage, Size: 256}},
	})
	if err != nil {
		t.Fatalf("CreateBindGroup: %v", err)
	}
	defer group.Release()

	enc, err := dev.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		t.Fatalf("BeginComputePass: %v", err)
	}
	// first, first, first, second, first: the first pipeline is set anew
	// twice (at the start and after the second), the second once.
	for _, i := range []int{0, 0, 0, 1, 0} {
		pass.SetPipeline(pipelines[i])
		pass.SetBindGroup(0, group, nil)
		pass.Dispatch(1, 1, 1)
	}
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	counts := map[any]int{}
	for _, ref := range enc.impl.TrackedRefs() {
		counts[ref]++
	}
	if got := counts[pipelines[0].impl.Ref()]; got != 1 {
		t.Errorf("first pipeline tracked %d times, want 1", got)
	}
	if got := counts[pipelines[1].impl.Ref()]; got != 1 {
		t.Errorf("second pipeline tracked %d times, want 1", got)
	}
	cmd, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	// The command buffer must own both pipelines independently of the caller.
	for _, pl := range pipelines {
		pl.Release()
	}
	if _, err := dev.Queue().Submit(cmd); err != nil {
		t.Fatalf("Submit: %v", err)
	}
}
