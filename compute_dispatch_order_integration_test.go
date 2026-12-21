//go:build integration && !darwin && !(js && wasm)

package wgpu_test

import (
	"context"
	"encoding/binary"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
	_ "github.com/trogonengine/gpu/internal/hal/vulkan"
)

// The dispatches of a compute pass see each other's writes on Vulkan, which
// puts a barrier only before a dispatch that depends on an earlier one: one
// that rewrites the same buffer, reads a buffer an earlier one wrote, or
// takes its workgroup counts from one.
//
//	go test -tags integration -run DispatchOrder .
func TestVulkanDispatchOrder(t *testing.T) {
	device := newVulkanTestDevice(t)
	queue := device.Queue()

	storage := func(binding uint32, kind gputypes.BufferBindingType) gputypes.BindGroupLayoutEntry {
		return gputypes.BindGroupLayoutEntry{
			Binding: binding, Visibility: wgpu.ShaderStageCompute,
			Buffer: &gputypes.BufferBindingLayout{Type: kind},
		}
	}
	rw := gputypes.BufferBindingTypeStorage
	ro := gputypes.BufferBindingTypeReadOnlyStorage

	// add increments the four words of its buffer.
	add := newDispatchOrderPipeline(t, device, `
@group(0) @binding(0) var<storage, read_write> data: array<u32, 4>;
@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) i: u32) { data[i] = data[i] + 1u; }
`, storage(0, rw))
	// double writes twice the words of src to dst.
	double := newDispatchOrderPipeline(t, device, `
@group(0) @binding(0) var<storage, read> src: array<u32, 4>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32, 4>;
@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) i: u32) { dst[i] = src[i] * 2u; }
`, storage(0, ro), storage(1, rw))
	// args writes the workgroup counts (2, 1, 1).
	args := newDispatchOrderPipeline(t, device, `
@group(0) @binding(0) var<storage, read_write> args: array<u32, 4>;
@compute @workgroup_size(1)
fn main() { args[0] = 2u; args[1] = 1u; args[2] = 1u; }
`, storage(0, rw))
	// count adds one to the word of its workgroup.
	count := newDispatchOrderPipeline(t, device, `
@group(0) @binding(0) var<storage, read_write> data: array<u32, 4>;
@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) id: vec3<u32>) { data[id.x] = data[id.x] + 1u; }
`, storage(0, rw))

	newBuffer := func(usage gputypes.BufferUsage) *wgpu.Buffer {
		buf, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 16, Usage: usage | wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	group := func(p *dispatchOrderPipeline, bufs ...*wgpu.Buffer) *wgpu.BindGroup {
		entries := make([]wgpu.BindGroupEntry, len(bufs))
		for i, b := range bufs {
			entries[i] = wgpu.BindGroupEntry{Binding: uint32(i), Buffer: b, Size: 16}
		}
		g, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{Layout: p.layout, Entries: entries})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(g.Release)
		return g
	}

	counters := []*wgpu.Buffer{newBuffer(0), newBuffer(0), newBuffer(0)}
	doubled := newBuffer(0)
	indirect := newBuffer(wgpu.BufferUsageIndirect)
	counted := newBuffer(0)
	counterGroups := make([]*wgpu.BindGroup, len(counters))
	for i, c := range counters {
		counterGroups[i] = group(add, c)
	}

	encoder, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	pass, err := encoder.BeginComputePass(nil)
	if err != nil {
		t.Fatal(err)
	}
	// 30 increments taking turns on three buffers, then 10 more on the first.
	pass.SetPipeline(add.pipeline)
	for i := range 30 {
		pass.SetBindGroup(0, counterGroups[i%len(counters)], nil)
		pass.Dispatch(1, 1, 1)
	}
	pass.SetBindGroup(0, counterGroups[0], nil)
	for range 10 {
		pass.Dispatch(1, 1, 1)
	}
	// A read of the first buffer after its writes.
	pass.SetPipeline(double.pipeline)
	pass.SetBindGroup(0, group(double, counters[0], doubled), nil)
	pass.Dispatch(1, 1, 1)
	// An indirect dispatch whose counts an earlier dispatch wrote.
	pass.SetPipeline(args.pipeline)
	pass.SetBindGroup(0, group(args, indirect), nil)
	pass.Dispatch(1, 1, 1)
	pass.SetPipeline(count.pipeline)
	pass.SetBindGroup(0, group(count, counted), nil)
	pass.DispatchIndirect(indirect, 0)
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	commands, err := encoder.Finish()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := queue.Submit(commands); err != nil {
		t.Fatal(err)
	}

	for _, check := range []struct {
		name string
		buf  *wgpu.Buffer
		want [4]uint32
	}{
		{"first counter", counters[0], [4]uint32{20, 20, 20, 20}},
		{"second counter", counters[1], [4]uint32{10, 10, 10, 10}},
		{"third counter", counters[2], [4]uint32{10, 10, 10, 10}},
		{"doubled", doubled, [4]uint32{40, 40, 40, 40}},
		{"indirect counts", indirect, [4]uint32{2, 1, 1, 0}},
		{"counted", counted, [4]uint32{1, 1, 0, 0}},
	} {
		if got := readDispatchOrderWords(t, device, check.buf); got != check.want {
			t.Errorf("%s = %v, want %v", check.name, got, check.want)
		}
	}
}

type dispatchOrderPipeline struct {
	layout   *wgpu.BindGroupLayout
	pipeline *wgpu.ComputePipeline
}

func newDispatchOrderPipeline(t *testing.T, device *wgpu.Device, wgsl string, entries ...gputypes.BindGroupLayoutEntry) *dispatchOrderPipeline {
	t.Helper()
	module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: wgsl})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(module.Release)
	bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Entries: entries})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(bgl.Release)
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{BindGroupLayouts: []*wgpu.BindGroupLayout{bgl}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(layout.Release)
	pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{Layout: layout, Module: module, EntryPoint: "main"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pipeline.Release)
	return &dispatchOrderPipeline{layout: bgl, pipeline: pipeline}
}

// readDispatchOrderWords copies the four words of buf to a mappable buffer
// and reads them.
func readDispatchOrderWords(t *testing.T, device *wgpu.Device, buf *wgpu.Buffer) [4]uint32 {
	t.Helper()
	staging, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 16, Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst})
	if err != nil {
		t.Fatal(err)
	}
	defer staging.Release()
	encoder, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	encoder.CopyBufferToBuffer(buf, 0, staging, 0, 16)
	commands, err := encoder.Finish()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := device.Queue().Submit(commands); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := staging.Map(ctx, wgpu.MapModeRead, 0, 16); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = staging.Unmap() }()
	rng, err := staging.MappedRange(0, 16)
	if err != nil {
		t.Fatal(err)
	}
	var words [4]uint32
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(rng.Bytes()[i*4:])
	}
	return words
}

func newVulkanTestDevice(t *testing.T) *wgpu.Device {
	t.Helper()
	instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: wgpu.BackendsVulkan})
	if err != nil {
		t.Skipf("CreateInstance: %v", err)
	}
	t.Cleanup(instance.Release)
	adapter, err := instance.RequestAdapter(nil)
	if err != nil {
		t.Skipf("RequestAdapter: %v", err)
	}
	t.Cleanup(adapter.Release)
	if got := adapter.Info().Backend; got != gputypes.BackendVulkan {
		t.Skipf("adapter backend is %v, want Vulkan", got)
	}
	device, err := adapter.RequestDevice(nil)
	if err != nil {
		t.Skipf("RequestDevice: %v", err)
	}
	t.Cleanup(device.Release)
	return device
}
