//go:build integration && !(js && wasm)

package wgpu_test

import (
	"encoding/binary"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
)

// asyncKit runs one compute program on either queue: every element of the
// storage buffer becomes a*x+b, as often as the uniform says.
type asyncKit struct {
	t        testing.TB
	d        *gw.Device
	layout   *gw.BindGroupLayout
	pipeline *gw.ComputePipeline
}

func newAsyncKit(t testing.TB, features ...gputypes.Feature) *asyncKit {
	d := openVulkan(t, append(features, gw.FeatureAsyncCompute)...)
	module := must(d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: `
struct Step { a: u32, b: u32, rounds: u32, spare: u32 };
@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(0) @binding(1) var<uniform> step: Step;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	var x = state[id.x];
	for (var i = 0u; i < step.rounds; i++) { x = x * step.a + step.b; }
	state[id.x] = x;
}`}))(t)
	layout := must(d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gw.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
		{Binding: 1, Visibility: gw.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform}},
	}}))(t)
	pl := must(d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{layout}}))(t)
	return &asyncKit{t, d, layout, must(d.CreateComputePipeline(&gw.ComputePipelineDescriptor{Layout: pl, Module: module, EntryPoint: "main"}))(t)}
}

func (k *asyncKit) buffer(size uint64, async bool) *gw.Buffer {
	k.t.Helper()
	return must(k.d.CreateBuffer(&gw.BufferDescriptor{Size: size, AsyncCompute: async,
		Usage: gw.BufferUsageStorage | gw.BufferUsageUniform | gw.BufferUsageCopySrc | gw.BufferUsageCopyDst}))(k.t)
}

func (k *asyncKit) group(state, step *gw.Buffer) *gw.BindGroup {
	k.t.Helper()
	return must(k.d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: k.layout, Entries: []gw.BindGroupEntry{
		{Binding: 0, Buffer: state, Size: state.Size()}, {Binding: 1, Buffer: step, Size: 16}}}))(k.t)
}

// run submits one step. The uniform is written on the queue that reads it.
func (k *asyncKit) run(async bool, group *gw.BindGroup, step *gw.Buffer, elements int, values ...uint32) {
	k.t.Helper()
	q := k.d.Queue()
	if async {
		q = k.d.AsyncQueue()
	}
	data := make([]byte, 16)
	for i, v := range values {
		binary.LittleEndian.PutUint32(data[4*i:], v)
	}
	if err := q.WriteBuffer(step, 0, data); err != nil {
		k.t.Fatal(err)
	}
	if _, err := q.Submit(k.record(async, group, elements)); err != nil {
		k.t.Fatal(err)
	}
}

func (k *asyncKit) record(async bool, group *gw.BindGroup, elements int) *gw.CommandBuffer {
	k.t.Helper()
	encoder, err := k.d.CreateCommandEncoder(&gw.CommandEncoderDescriptor{AsyncCompute: async})
	if err != nil {
		k.t.Fatal(err)
	}
	pass, err := encoder.BeginComputePass(nil)
	if err != nil {
		k.t.Fatal(err)
	}
	pass.SetPipeline(k.pipeline)
	pass.SetBindGroup(0, group, nil)
	pass.Dispatch(uint32(elements/64), 1, 1)
	if err := pass.End(); err != nil {
		k.t.Fatal(err)
	}
	commands, err := encoder.Finish()
	if err != nil {
		k.t.Fatal(err)
	}
	return commands
}

func (k *asyncKit) read(b *gw.Buffer) []byte {
	k.t.Helper()
	stage := must(k.d.CreateBuffer(&gw.BufferDescriptor{Size: b.Size(), Usage: gw.BufferUsageMapRead | gw.BufferUsageCopyDst}))(k.t)
	encoder, err := k.d.CreateCommandEncoder(nil)
	if err != nil {
		k.t.Fatal(err)
	}
	encoder.CopyBufferToBuffer(b, 0, stage, 0, b.Size())
	submit(k.t, k.d, encoder)
	return readBuffer(k.t, stage, b.Size())
}

// TestVulkanAsyncOrder hands one buffer from queue to queue. The steps do not
// commute, so a missing wait in either direction changes the numbers, and the
// long ones give a missing wait time to show.
func TestVulkanAsyncOrder(t *testing.T) {
	k := newAsyncKit(t)
	const elements, turns = 1 << 20, 40
	state := k.buffer(4*elements, true)
	mine, theirs := k.buffer(16, true), k.buffer(16, false)
	onAsync, onFirst := k.group(state, mine), k.group(state, theirs)
	start := make([]byte, 4*elements)
	want := make([]uint32, 4)
	for i := range elements {
		binary.LittleEndian.PutUint32(start[4*i:], uint32(i))
	}
	for i := range want {
		want[i] = uint32(i)
	}
	if err := k.d.AsyncQueue().WriteBuffer(state, 0, start); err != nil {
		t.Fatal(err)
	}
	for turn := range uint32(turns) {
		// Sometimes two steps on a queue in a row, for the order inside one.
		async := turn%3 != 1
		a, b, rounds := 3+2*turn, 1+turn, 1+(turn%4)*1500
		if async {
			k.run(true, onAsync, mine, elements, a, b, rounds)
		} else {
			k.run(false, onFirst, theirs, elements, a, b, rounds)
		}
		for i := range want {
			for range rounds {
				want[i] = want[i]*a + b
			}
		}
	}
	got := k.read(state)
	for i, w := range want {
		if g := binary.LittleEndian.Uint32(got[4*i:]); g != w {
			t.Errorf("element %d = %d, want %d", i, g, w)
		}
	}
	if k.d.AsyncQueue().LastSubmissionIndex() == k.d.Queue().LastSubmissionIndex() {
		t.Error("both queues count the same submissions")
	}
}

// TestVulkanAsyncLifetime releases what the second queue still uses, also
// with the device right behind it.
func TestVulkanAsyncLifetime(t *testing.T) {
	k := newAsyncKit(t)
	const elements = 1 << 18
	for range 20 {
		state, step := k.buffer(4*elements, true), k.buffer(16, true)
		group := k.group(state, step)
		k.run(true, group, step, elements, 3, 1, 400)
		group.Release()
		state.Release()
		step.Release()
	}
	if err := k.d.WaitIdle(); err != nil {
		t.Fatal(err)
	}
	state, step := k.buffer(4*elements, true), k.buffer(16, true)
	group := k.group(state, step)
	k.run(true, group, step, elements, 3, 1, 400)
	k.record(true, group, elements) // never submitted
}

func TestVulkanAsyncLimits(t *testing.T) {
	k := newAsyncKit(t)
	shared, plain := k.buffer(1024, true), k.buffer(1024, false)
	step := k.buffer(16, true)
	if err := k.d.AsyncQueue().WriteBuffer(plain, 0, make([]byte, 16)); err == nil {
		t.Error("the second queue wrote a buffer of the first")
	}
	good, bad := k.group(shared, step), k.group(plain, step)
	for name, try := range map[string]func() (uint64, error){
		"a buffer of the first queue":     func() (uint64, error) { return k.d.AsyncQueue().Submit(k.record(true, bad, 64)) },
		"commands of the first queue":     func() (uint64, error) { return k.d.AsyncQueue().Submit(k.record(false, good, 64)) },
		"commands for the second, on the": func() (uint64, error) { return k.d.Queue().Submit(k.record(true, good, 64)) },
	} {
		if _, err := try(); err == nil {
			t.Errorf("accepted %s", name)
		}
	}
	for _, usage := range []gputypes.BufferUsage{gw.BufferUsageMapRead | gw.BufferUsageCopyDst, gw.BufferUsageMapWrite | gw.BufferUsageCopySrc} {
		if b, err := k.d.CreateBuffer(&gw.BufferDescriptor{Size: 64, Usage: usage, AsyncCompute: true}); err == nil {
			b.Release()
			t.Error("accepted a mapped buffer for two queues")
		}
	}
	encoder, err := k.d.CreateCommandEncoder(&gw.CommandEncoderDescriptor{AsyncCompute: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := encoder.BeginRenderPass(&gw.RenderPassDescriptor{}); err == nil {
		t.Error("the second queue draws")
	}
	encoder.DiscardEncoding()
	// The queue goes on after a refused submission.
	k.run(true, good, step, 256, 1, 7, 1)
	if got := binary.LittleEndian.Uint32(k.read(shared)); got != 7 {
		t.Errorf("after errors = %d, want 7", got)
	}
}

func TestVulkanAsyncNeedsFeature(t *testing.T) {
	d := openVulkan(t)
	if d.AsyncQueue() != nil {
		t.Error("a second queue without asking for one")
	}
	if b, err := d.CreateBuffer(&gw.BufferDescriptor{Size: 64, Usage: gw.BufferUsageStorage, AsyncCompute: true}); err == nil {
		b.Release()
		t.Error("a buffer for two queues without asking for one")
	}
	if _, err := d.CreateCommandEncoder(&gw.CommandEncoderDescriptor{AsyncCompute: true}); err == nil {
		t.Error("an encoder for a second queue without asking for one")
	}
}

// BenchmarkVulkanAsyncOverlap is the time of two equal pieces of work, both
// on the first queue and then one on each. Equal times mean that the card
// does not run the queues side by side.
func BenchmarkVulkanAsyncOverlap(b *testing.B) {
	k := newAsyncKit(b)
	const elements = 1 << 18
	for _, async := range []bool{false, true} {
		name := "one queue"
		if async {
			name = "two queues"
		}
		x, y := k.buffer(4*elements, false), k.buffer(4*elements, true)
		s, u := k.buffer(16, false), k.buffer(16, true)
		first, second := k.group(x, s), k.group(y, u)
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				k.run(async, second, u, elements, 3, 1, 4000)
				k.run(false, first, s, elements, 3, 1, 4000)
				if err := k.d.WaitIdle(); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(b.Elapsed())/float64(b.N)/float64(time.Millisecond), "ms")
		})
	}
}

// The times of a pass on the second queue are resolved on the first, which
// has to wait for them: each pass begins after the one before it ended.
func TestVulkanAsyncTimestamps(t *testing.T) {
	k := newAsyncKit(t, gputypes.FeatureTimestampQuery)
	const elements = 1 << 18
	state, step := k.buffer(4*elements, true), k.buffer(16, true)
	group := k.group(state, step)
	set := must(k.d.CreateQuerySet(&gw.QuerySetDescriptor{Type: gw.QueryTypeTimestamp, Count: 2}))(t)
	times := must(k.d.CreateBuffer(&gw.BufferDescriptor{Size: 16, Usage: gw.BufferUsageQueryResolve | gw.BufferUsageCopySrc}))(t)
	begin, end := uint32(0), uint32(1)
	last := uint64(0)
	for i := range 8 {
		if err := k.d.AsyncQueue().WriteBuffer(step, 0, []byte{3, 0, 0, 0, 1, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0}); err != nil {
			t.Fatal(err)
		}
		encoder, err := k.d.CreateCommandEncoder(&gw.CommandEncoderDescriptor{AsyncCompute: true})
		if err != nil {
			t.Fatal(err)
		}
		pass, err := encoder.BeginComputePass(&gw.ComputePassDescriptor{TimestampWrites: &gw.ComputePassTimestampWrites{
			QuerySet: set, BeginningOfPassWriteIndex: &begin, EndOfPassWriteIndex: &end}})
		if err != nil {
			t.Fatal(err)
		}
		pass.SetPipeline(k.pipeline)
		pass.SetBindGroup(0, group, nil)
		pass.Dispatch(elements/64, 1, 1)
		if err := pass.End(); err != nil {
			t.Fatal(err)
		}
		commands, err := encoder.Finish()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := k.d.AsyncQueue().Submit(commands); err != nil {
			t.Fatal(err)
		}
		if encoder, err = k.d.CreateCommandEncoder(nil); err != nil {
			t.Fatal(err)
		}
		encoder.ResolveQuerySet(set, 0, 2, times, 0)
		submit(t, k.d, encoder)
		data := k.read(times)
		from, to := binary.LittleEndian.Uint64(data), binary.LittleEndian.Uint64(data[8:])
		if from < last || to <= from {
			t.Fatalf("pass %d ran from %d to %d, and the one before it ended at %d", i, from, to, last)
		}
		last = to
	}
}
