// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (linux || windows) && !(js && wasm)

package gles

import (
	"fmt"
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/gles/gl"
)

// frameObjects are the resources a test frame records, and a name for each,
// so that a recorded pointer can be compared across frames and printed.
type frameObjects struct {
	names                     map[uintptr]string
	color, msaa, depth        *Texture
	colorView, msaaView       *TextureView
	depthView                 *TextureView
	vertices, instances       *Buffer
	indices, args, storage    *Buffer
	pipeline, strip           *RenderPipeline
	compute                   *ComputePipeline
	group, dynamicGroup       *BindGroup
	occlusion, timestamps     *QuerySet
	beginTimestamp, endOfPass uint32
}

func newFrameObjects() *frameObjects {
	size := hal.Extent3D{Width: 64, Height: 32, DepthOrArrayLayers: 1}
	o := &frameObjects{
		color:      &Texture{id: 1, target: gl.TEXTURE_2D, format: gputypes.TextureFormatRGBA8Unorm, size: size},
		msaa:       &Texture{id: 2, target: gl.TEXTURE_2D_MULTISAMPLE, format: gputypes.TextureFormatRGBA8Unorm, size: size},
		depth:      &Texture{id: 3, target: gl.TEXTURE_2D, format: gputypes.TextureFormatDepth24PlusStencil8, size: size},
		vertices:   &Buffer{id: 11, size: 4096},
		instances:  &Buffer{id: 12, size: 4096},
		indices:    &Buffer{id: 13, size: 4096},
		args:       &Buffer{id: 14, size: 4096},
		storage:    &Buffer{id: 15, size: 4096},
		occlusion:  &QuerySet{queries: []uint32{31, 32}, target: gl.ANY_SAMPLES_PASSED},
		timestamps: &QuerySet{queries: []uint32{41, 42}, target: gl.TIMESTAMP},
		endOfPass:  1,
	}
	o.colorView = &TextureView{texture: o.color}
	o.msaaView = &TextureView{texture: o.msaa}
	o.depthView = &TextureView{texture: o.depth}
	layout := &PipelineLayout{groupInfos: []BindGroupLayoutInfo{
		{BindingToSlot: []uint8{0, 0, 0}},
		{BindingToSlot: []uint8{1}},
	}}
	buffers := []gputypes.VertexBufferLayout{
		{ArrayStride: 12, Attributes: []gputypes.VertexAttribute{{Format: gputypes.VertexFormatFloat32x3}}},
		{ArrayStride: 16, StepMode: gputypes.VertexStepModeInstance, Attributes: []gputypes.VertexAttribute{
			{Format: gputypes.VertexFormatFloat32x4, ShaderLocation: 1},
		}},
	}
	o.pipeline = &RenderPipeline{
		programID: 21, layout: layout, vertexBuffers: buffers,
		primitiveTopology: gputypes.PrimitiveTopologyTriangleList,
		depthStencil:      &hal.DepthStencilState{Format: gputypes.TextureFormatDepth24PlusStencil8, StencilReadMask: 0xFF},
		colorTargets:      []ColorTargetDesc{{}}, samplerBindMap: samplerBindMap{0: 1},
		firstInstanceLocation: 5,
	}
	o.strip = &RenderPipeline{
		programID: 22, layout: layout, vertexBuffers: buffers[:1],
		primitiveTopology:     gputypes.PrimitiveTopologyTriangleStrip,
		firstInstanceLocation: -1,
	}
	o.compute = &ComputePipeline{programID: 23, layout: layout, samplerBindMap: samplerBindMap{0: 1}}
	o.group = &BindGroup{layout: &BindGroupLayout{}, entries: []gputypes.BindGroupEntry{
		{Binding: 0, Resource: gputypes.BufferBinding{Buffer: 15, Size: 64}},
		{Binding: 1, Resource: gputypes.TextureViewBinding{}},
		{Binding: 2, Resource: gputypes.SamplerBinding{Sampler: 51}},
	}, views: []*TextureView{nil, o.colorView, nil}}
	o.dynamicGroup = &BindGroup{layout: &BindGroupLayout{}, entries: []gputypes.BindGroupEntry{
		{Binding: 0, Resource: gputypes.BufferBinding{Buffer: 15, Size: 64}},
	}, views: []*TextureView{nil}}

	o.names = map[uintptr]string{}
	v := reflect.ValueOf(o).Elem()
	for i := range v.NumField() {
		if f := v.Field(i); f.Kind() == reflect.Pointer {
			o.names[f.Pointer()] = v.Type().Field(i).Name
		}
	}
	return o
}

// recordMixedFrame records one frame with every kind of pass and draw. seed
// changes the recorded values, so two frames never hold the same ones.
func recordMixedFrame(enc *CommandEncoder, o *frameObjects, seed uint32) {
	enc.BeginDebugMarker("frame")
	enc.TransitionBuffers([]hal.BufferBarrier{{Usage: hal.BufferUsageTransition{OldUsage: gputypes.BufferUsageStorage}}})
	enc.TransitionTextures([]hal.TextureBarrier{{Usage: hal.TextureUsageTransition{OldUsage: gputypes.TextureUsageStorageBinding}}})
	enc.ClearBuffer(o.storage, uint64(seed), 16)
	enc.CopyBufferToBuffer(o.vertices, o.storage, []hal.BufferCopy{{SrcOffset: uint64(seed), Size: 4}, {DstOffset: 8, Size: 4}})
	enc.CopyBufferToTexture(o.storage, o.color, []hal.BufferTextureCopy{{Size: hal.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1}}})

	cp := enc.BeginComputePass(&hal.ComputePassDescriptor{TimestampWrites: &hal.ComputePassTimestampWrites{
		QuerySet: o.timestamps, BeginningOfPassWriteIndex: &o.beginTimestamp, EndOfPassWriteIndex: &o.endOfPass,
	}})
	cp.SetPipeline(o.compute)
	cp.SetBindGroup(0, o.group, nil)
	cp.Dispatch(seed, 2, 3)
	cp.DispatchIndirect(o.args, 16)
	cp.End()

	for pass := range uint32(2) {
		rp := enc.BeginRenderPass(&hal.RenderPassDescriptor{
			ColorAttachments: []hal.RenderPassColorAttachment{{
				View: o.msaaView, ResolveTarget: o.colorView, LoadOp: gputypes.LoadOpClear, ClearValue: gputypes.Color{R: 1, A: 1},
			}},
			DepthStencilAttachment: &hal.RenderPassDepthStencilAttachment{
				View: o.depthView, DepthLoadOp: gputypes.LoadOpClear, DepthClearValue: 1,
				StencilLoadOp: gputypes.LoadOpClear, StencilClearValue: 7,
			},
			OcclusionQuerySet: o.occlusion,
		})
		rp.SetViewport(gputypes.Viewport{X: 1, Width: 32, Height: 16, MaxDepth: 1})
		rp.SetScissorRect(gputypes.ScissorRect{X: seed, Width: 8, Height: 8})
		rp.SetBlendConstant(&gputypes.Color{G: 0.5})
		rp.SetPipeline(o.pipeline)
		rp.SetStencilReference(seed + pass)
		rp.SetVertexBuffer(0, o.vertices, 0)
		rp.SetVertexBuffer(1, o.instances, uint64(seed))
		rp.SetIndexBuffer(o.indices, gputypes.IndexFormatUint16, 4)
		rp.SetBindGroup(0, o.group, nil)
		offsets := []uint32{0}
		for i := range uint32(40) {
			offsets[0] = seed + i*256 // the encoder must copy the offsets
			rp.SetBindGroup(1, o.dynamicGroup, offsets)
			rp.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 3 + i, InstanceCount: 1, FirstInstance: i / 8, BaseVertex: -1})
		}
		rp.BeginOcclusionQuery(1)
		rp.SetPipeline(o.strip)
		rp.Draw(gputypes.DrawArgs{VertexCount: seed, InstanceCount: 2, FirstVertex: 1})
		rp.EndOcclusionQuery(1)
		rp.DrawIndirect(o.args, 0, 2)
		rp.DrawIndexedIndirect(o.args, 0, 1)
		rp.End()
	}
	enc.EndDebugMarker()
}

// dumpCommands prints commands one per line with every value they hold,
// following pointers to anything that is not a named frame object.
func dumpCommands(o *frameObjects, commands []Command) string {
	var b strings.Builder
	var value func(v reflect.Value)
	value = func(v reflect.Value) {
		switch v.Kind() {
		case reflect.Pointer, reflect.Interface:
			switch {
			case v.IsNil():
				b.WriteString("nil")
			case v.Kind() == reflect.Pointer && o.names[v.Pointer()] != "":
				b.WriteString(o.names[v.Pointer()])
			default:
				value(v.Elem())
			}
		case reflect.Struct:
			b.WriteString(v.Type().Name() + "{")
			for i := range v.NumField() {
				if f := v.Field(i); !f.IsZero() {
					b.WriteString(" " + v.Type().Field(i).Name + ":")
					value(f)
				}
			}
			b.WriteString(" }")
		case reflect.Slice, reflect.Array:
			b.WriteString("[")
			for i := range v.Len() {
				b.WriteString(" ")
				value(v.Index(i))
			}
			b.WriteString(" ]")
		default:
			fmt.Fprint(&b, v)
		}
	}
	for _, c := range commands {
		value(reflect.ValueOf(c))
		b.WriteString("\n")
	}
	return b.String()
}

// mixedFrame records a mixed frame on enc and returns its command buffer.
func mixedFrame(t testing.TB, enc *CommandEncoder, o *frameObjects, seed uint32) *CommandBuffer {
	t.Helper()
	if err := enc.BeginEncoding("frame"); err != nil {
		t.Fatal(err)
	}
	recordMixedFrame(enc, o, seed)
	cb, err := enc.EndEncoding()
	if err != nil {
		t.Fatal(err)
	}
	return cb.(*CommandBuffer)
}

// TestMixedFrameCommands compares the commands of a mixed frame with
// testdata/mixed_frame.txt, which was written when every command was its own
// heap object. The commands run in this order with these values, so equal
// text means equal GL calls.
func TestMixedFrameCommands(t *testing.T) {
	want, err := os.ReadFile("testdata/mixed_frame.txt")
	if err != nil {
		t.Fatal(err)
	}
	wantLines := strings.Split(strings.ReplaceAll(string(want), "\r\n", "\n"), "\n")
	o := newFrameObjects()
	enc := &CommandEncoder{maxColorAttachments: 4, vao: 9}
	for _, state := range []string{"new", "reused"} {
		cb := mixedFrame(t, enc, o, 3)
		got := strings.Split(dumpCommands(o, cb.commands), "\n")
		if len(got) != len(wantLines) {
			t.Fatalf("%s encoder: %d commands, want %d", state, len(got)-1, len(wantLines)-1)
		}
		for i := range got {
			if got[i] != wantLines[i] {
				t.Fatalf("%s encoder: command %d is\n%s\nwant\n%s", state, i, got[i], wantLines[i])
			}
		}
		enc.ResetAll([]hal.CommandBuffer{cb})
		// Leave other values in the memory before it is used again.
		enc.ResetAll([]hal.CommandBuffer{mixedFrame(t, enc, o, 1000)})
	}
}

// assertEmpty fails for every slab of m that holds a value, in use or left
// behind in a chunk, and for a command left in the list. It walks the fields,
// so a slab that reset forgets is found.
func assertEmpty(t *testing.T, m *commandMemory) {
	t.Helper()
	for i, c := range m.list[:cap(m.list)] {
		if c != nil {
			t.Fatalf("the command list still holds %T at %d", c, i)
		}
	}
	v := reflect.ValueOf(m).Elem()
	for i := range v.NumField() {
		name, f := v.Type().Field(i).Name, v.Field(i)
		if f.Kind() != reflect.Struct {
			continue
		}
		if f.FieldByName("cur").Int() != 0 {
			t.Errorf("%s was not reset", name)
		}
		chunks := f.FieldByName("chunks")
		for j := range chunks.Len() {
			c := chunks.Index(j)
			if c.Len() != 0 {
				t.Errorf("%s chunk %d still has %d values", name, j, c.Len())
			}
			for k, all := 0, c.Slice(0, c.Cap()); k < all.Len(); k++ {
				if !all.Index(k).IsZero() {
					t.Fatalf("%s chunk %d still holds a value at %d", name, j, k)
				}
			}
		}
	}
}

// Every way a recording ends gives its memory back empty, or not at all.
func TestCommandMemoryIsReusedEmpty(t *testing.T) {
	o := newFrameObjects()
	enc := &CommandEncoder{}
	first := mixedFrame(t, enc, o, 1)
	mem := first.mem
	if mem == nil || enc.mem != nil {
		t.Fatal("EndEncoding did not hand the memory to the command buffer")
	}

	// Submitted or released: ResetAll.
	enc.ResetAll([]hal.CommandBuffer{first, nil, (*CommandBuffer)(nil)})
	if enc.mem != mem || first.mem != nil || first.commands != nil {
		t.Fatal("ResetAll did not take the memory back")
	}
	assertEmpty(t, mem)

	// Abandoned while recording, with and without DiscardEncoding.
	_ = enc.BeginEncoding("discarded")
	recordMixedFrame(enc, o, 2)
	enc.DiscardEncoding()
	if enc.mem != mem || enc.commands != nil {
		t.Fatal("DiscardEncoding did not keep the memory")
	}
	assertEmpty(t, mem)
	_ = enc.BeginEncoding("dropped")
	recordMixedFrame(enc, o, 3)
	_ = enc.BeginEncoding("next")
	if len(enc.commands) != 0 {
		t.Fatal("BeginEncoding kept commands")
	}
	assertEmpty(t, mem)

	// A second ResetAll with the stale handle must not touch the recording
	// that uses the memory now.
	recordMixedFrame(enc, o, 4)
	want := dumpCommands(o, enc.commands)
	enc.ResetAll([]hal.CommandBuffer{first})
	first.Destroy()
	if got := dumpCommands(o, enc.commands); got != want {
		t.Fatal("a stale command buffer changed the current recording")
	}
}

// A finished command buffer keeps its commands while the same encoder and
// others record, until ResetAll names it.
func TestPendingCommandBufferIsNotReused(t *testing.T) {
	o := newFrameObjects()
	enc := &CommandEncoder{}
	enc.ResetAll([]hal.CommandBuffer{mixedFrame(t, enc, o, 1)}) // memory to reuse
	const frames = 4
	pending := make([]hal.CommandBuffer, 0, frames)
	want := make([]string, 0, frames)
	for seed := range uint32(frames) {
		cb := mixedFrame(t, enc, o, 10+seed)
		pending = append(pending, cb)
		want = append(want, dumpCommands(o, cb.commands))
	}
	enc.ResetAll(pending[:1])
	freed := mixedFrame(t, enc, o, 99)
	(&Device{}).FreeCommandBuffer(freed)
	for i, cb := range pending[1:] {
		if dumpCommands(o, cb.(*CommandBuffer).commands) != want[i+1] {
			t.Errorf("pending command buffer %d changed", i+1)
		}
	}
	// Several buffers given back at once: one is kept, all are emptied.
	enc.ResetAll(pending[1:])
	for i, cb := range pending {
		if c := cb.(*CommandBuffer); c.commands != nil || c.mem != nil {
			t.Errorf("command buffer %d still holds its commands", i)
		}
	}
	assertEmpty(t, enc.mem)
}

// Encoders share no memory: each goroutine records, checks and recycles its
// own, handing the finished buffer through a channel as Submit and the
// completion poll do.
func TestConcurrentEncoders(t *testing.T) {
	type finished struct {
		enc  *CommandEncoder
		cb   *CommandBuffer
		want string
	}
	o := newFrameObjects()
	done := make(chan finished, 8)
	free := make(chan *CommandEncoder, 8)
	for range cap(free) {
		free <- &CommandEncoder{}
	}
	const recorders, frames = 4, 20
	var wg sync.WaitGroup
	for r := range uint32(recorders) {
		wg.Go(func() {
			for f := range uint32(frames) {
				seed := r*1000 + f
				enc := <-free
				cb := mixedFrame(t, enc, o, seed)
				done <- finished{enc, cb, dumpCommands(o, mixedFrame(t, &CommandEncoder{}, o, seed).commands)}
			}
		})
	}
	for range recorders * frames {
		f := <-done
		if dumpCommands(o, f.cb.commands) != f.want {
			t.Error("a command buffer differs from the same frame on a new encoder")
		}
		f.enc.ResetAll([]hal.CommandBuffer{f.cb})
		free <- f.enc
	}
	wg.Wait()
}

func TestSlab(t *testing.T) {
	var s slab[uint32]
	const n = (slabKeptChunks + 5) * slabMaxChunk
	ptrs := make([]*uint32, 0, n)
	for i := range uint32(n) {
		ptrs = append(ptrs, s.add(i))
	}
	for i, p := range ptrs {
		if *p != uint32(i) {
			t.Fatalf("value %d = %d: a chunk moved", i, *p)
		}
	}
	s.reset()
	if len(s.chunks) != slabKeptChunks {
		t.Errorf("reset kept %d chunks, want %d", len(s.chunks), slabKeptChunks)
	}

	// A slice that does not fit the open chunk goes whole into a later one,
	// and appending to a result must not reach its neighbor.
	a, b := s.addSlice([]uint32{1, 2, 3, 4, 5}), s.addSlice([]uint32{6, 7, 8, 9, 10})
	c := s.addSlice(make([]uint32, slabMaxChunk+1))
	d := s.addSlice([]uint32{11})
	_ = append(b, 99)
	if fmt.Sprint(a, b, len(c), d) != "[1 2 3 4 5] [6 7 8 9 10] 1025 [11]" {
		t.Errorf("addSlice stored %v %v %d %v", a, b, len(c), d)
	}
	if s.addSlice(nil) != nil {
		t.Error("addSlice(nil) is not nil")
	}
}

// Recording a second frame of the same size allocates a fixed number of
// objects per pass and none per draw.
func TestRecordingDrawsDoesNotAllocate(t *testing.T) {
	o := newFrameObjects()
	enc := &CommandEncoder{}
	desc := &hal.RenderPassDescriptor{}
	offsets, buffers := []uint32{0}, make([]hal.CommandBuffer, 1)
	frame := func(draws int) func() {
		return func() {
			_ = enc.BeginEncoding("")
			rp := enc.BeginRenderPass(desc)
			for i := range draws {
				offsets[0] = uint32(i)
				rp.SetPipeline(o.pipeline)
				rp.SetBindGroup(0, o.group, nil)
				rp.SetBindGroup(1, o.dynamicGroup, offsets)
				rp.SetVertexBuffer(0, o.vertices, uint64(i))
				rp.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 3})
				rp.Draw(gputypes.DrawArgs{VertexCount: 3})
			}
			rp.End()
			buffers[0], _ = enc.EndEncoding()
			enc.ResetAll(buffers)
		}
	}
	few, many := testing.AllocsPerRun(20, frame(10)), testing.AllocsPerRun(20, frame(2000))
	if many > few {
		t.Errorf("2000 draws allocate %v objects, 10 draws %v", many, few)
	}
}

// BenchmarkRecordDraws records a render pass of n draws, each with its own
// dynamic offset and every 16th with another pipeline and vertex buffer, and
// recycles the encoder as the core does once the GPU is done.
func BenchmarkRecordDraws(b *testing.B) {
	for _, n := range []int{1000, 10000} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			o := newFrameObjects()
			enc := &CommandEncoder{maxColorAttachments: 4, vao: 9}
			desc := &hal.RenderPassDescriptor{ColorAttachments: []hal.RenderPassColorAttachment{{View: o.colorView}}}
			offsets := []uint32{0}
			buffers := make([]hal.CommandBuffer, 1)
			b.ReportAllocs()
			for b.Loop() {
				_ = enc.BeginEncoding("frame")
				rp := enc.BeginRenderPass(desc)
				rp.SetIndexBuffer(o.indices, gputypes.IndexFormatUint16, 0)
				for i := range n {
					if i%16 == 0 {
						rp.SetPipeline(o.pipeline)
						rp.SetVertexBuffer(0, o.vertices, 0)
						rp.SetBindGroup(0, o.group, nil)
					}
					offsets[0] = uint32(i) * 256
					rp.SetBindGroup(1, o.dynamicGroup, offsets)
					rp.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 36, InstanceCount: 1})
				}
				rp.End()
				buffers[0], _ = enc.EndEncoding()
				enc.ResetAll(buffers)
			}
		})
	}
}
