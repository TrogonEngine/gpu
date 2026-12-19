//go:build !(js && wasm)

package encoder

import (
	"errors"
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/core/track"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/pipeline"
	"github.com/trogonengine/gpu/internal/resource"
)

type vertexHandle struct {
	testHALBuffer
	id int
}

type vertexCall struct {
	slot   uint32
	buffer hal.Buffer
	offset uint64
}

type bindingRecorder struct {
	hal.RenderPassEncoder
	calls []vertexCall
}

func (r *bindingRecorder) SetVertexBuffer(slot uint32, buf hal.Buffer, offset uint64) {
	r.calls = append(r.calls, vertexCall{slot, buf, offset})
}
func (*bindingRecorder) End() {}

type bindingEncoder struct {
	testHALCommandEncoder
	recorder *bindingRecorder
}

func (e bindingEncoder) BeginRenderPass(*hal.RenderPassDescriptor) hal.RenderPassEncoder {
	return e.recorder
}

func TestVertexBindingChangesAndBundleReset(t *testing.T) {
	device, view := newTestCoreDevice(t)
	recorder := &bindingRecorder{}
	enc, err := device.CreateCommandEncoderWithHAL(bindingEncoder{recorder: recorder}, "bindings")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := enc.BeginRenderPass(&core.RenderPassDescriptor{})
	if err != nil {
		t.Fatal(err)
	}
	owner := &CommandEncoder{core: enc}
	pass := &RenderPassEncoder{core: raw, encoder: owner}
	newVertex := func(id int) *resource.Buffer {
		buf := core.NewBuffer(vertexHandle{id: id}, device, gputypes.BufferUsageVertex, 64, "vertex")
		buf.Ref = core.NewResourceRef("vertex", buf.Destroy)
		t.Cleanup(buf.Destroy)
		return resource.NewBuffer(buf, view)
	}
	a, b := newVertex(1), newVertex(2)
	pass.SetVertexBuffer(0, a, 0)
	pass.SetVertexBuffer(0, a, 0)
	pass.SetVertexBuffer(0, a, 8)
	pass.SetVertexBuffer(1, a, 8)
	pass.SetVertexBuffer(1, b, 8)
	pass.resetBundleState()
	pass.SetVertexBuffer(1, b, 8)
	if len(owner.UsedBuffers()) != 2 {
		t.Fatal("both buffers must survive until submit")
	}
	want := []vertexCall{{0, vertexHandle{id: 1}, 0}, {0, vertexHandle{id: 1}, 8}, {1, vertexHandle{id: 1}, 8}, {1, vertexHandle{id: 2}, 8}, {1, vertexHandle{id: 2}, 8}}
	if !slices.Equal(recorder.calls, want) {
		t.Fatalf("got vertex bindings %+v, want %+v", recorder.calls, want)
	}
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	owner.DiscardEncoding()
}

func TestPipelineSwitchRetainsReferencesAndRechecksSizes(t *testing.T) {
	owner := &CommandEncoder{}
	pass := &RenderPassEncoder{encoder: owner, core: &core.CoreRenderPassEncoder{}}
	layout := rebindLayout(false)
	group := resource.NewBindGroup(&resource.BindGroupInit{Layout: layout, LateBufferBindingInfos: []resource.LateBufferBindingInfo{{Size: 64}}})
	pass.binder.SetGroup(0, group, nil)
	var dropped []string
	makePipeline := func(name string, size uint64) *pipeline.RenderPipeline {
		init := pipeline.RenderPipelineInit{BindGroupLayouts: []*resource.BindGroupLayout{layout}, Ref: core.NewResourceRef(name, func() { dropped = append(dropped, name) })}
		init.LateSizedBufferGroups[0].ShaderSizes = []uint64{size}
		return pipeline.NewRenderPipeline(&init)
	}
	a, b, large := makePipeline("a", 64), makePipeline("b", 64), makePipeline("large", 128)
	for range 64 {
		pass.SetPipeline(a)
		pass.SetPipeline(b)
		if err := pass.binder.CheckLateBufferBindings(); err != nil {
			t.Fatal(err)
		}
	}
	pass.SetPipeline(large)
	if !errors.Is(pass.binder.CheckLateBufferBindings(), errLateBufferTooSmall) {
		t.Fatal("larger shader requirement went unchecked")
	}
	pass.SetPipeline(a)
	if err := pass.binder.CheckLateBufferBindings(); err != nil {
		t.Fatal(err)
	}
	a.Release()
	b.Release()
	large.Release()
	if len(dropped) != 0 || len(owner.TrackedRefs()) != 3 {
		t.Fatalf("dropped %v, retained %d", dropped, len(owner.TrackedRefs()))
	}
	for _, ref := range owner.TrackedRefs() {
		ref.Drop()
	}
	slices.Sort(dropped)
	if !slices.Equal(dropped, []string{"a", "b", "large"}) {
		t.Fatalf("released %v", dropped)
	}
}

func TestComputeSwitchRejectsStaleBindings(t *testing.T) {
	pass := &ComputePassEncoder{core: &core.CoreComputePassEncoder{}, encoder: &CommandEncoder{}}
	layout := rebindLayout(false)
	makePipeline := func(l *resource.BindGroupLayout) *pipeline.ComputePipeline {
		return pipeline.NewComputePipeline(&pipeline.ComputePipelineInit{BindGroupLayouts: []*resource.BindGroupLayout{l}})
	}
	pass.SetPipeline(makePipeline(layout))
	pass.binder.SetGroup(0, rebindGroup(layout), nil)
	if err := pass.binder.CheckCompatibility(); err != nil {
		t.Fatal(err)
	}
	pass.scopeReady = true
	pass.SetPipeline(makePipeline(layout))
	if !pass.scopeReady {
		t.Fatal("equivalent switch discarded resource usages")
	}
	pass.SetPipeline(makePipeline(rebindLayout(true)))
	if pass.scopeReady || !errors.Is(pass.binder.CheckCompatibility(), ErrBindGroupIncompatible) {
		t.Fatal("incompatible layout reused prior dispatch checks")
	}
}

// A group needs only one lifetime reference, but its usages belong to
// every pass that binds it, including a pass after compute used it.
func TestBindGroupUsageDoesNotLeakAcrossPasses(t *testing.T) {
	rig := newBundleTestRig(t)
	owner, pass := rig.beginPass(t, false)
	defer owner.DiscardEncoding()
	buf := newTestResourceBuffer(t, rig.device, rig.view, 64, gputypes.BufferUsageUniform|gputypes.BufferUsageStorage, "shared")
	usages := func(use track.BufferUses) *core.BindGroupUsages {
		return &core.BindGroupUsages{Buffers: []core.BindGroupBufferUse{{Buffer: buf.CoreBuffer(), Usage: use}}}
	}
	layout := rebindLayout(false)
	group := resource.NewBindGroup(&resource.BindGroupInit{Layout: layout, BoundBuffers: []*resource.Buffer{buf}, Usages: usages(track.BufferUsesUniform)})
	other := rebindGroup(layout)
	trackBindGroup(owner, group, 0)
	for i := range 2 {
		if i != 0 {
			var err error
			pass, err = owner.BeginRenderPass(&RenderPassDescriptor{})
			if err != nil {
				t.Fatal(err)
			}
		}
		pass.SetBindGroup(0, group, nil)
		pass.SetBindGroup(0, other, nil)
		pass.SetBindGroup(0, group, nil)
		if err := pass.core.MergeBindGroup(usages(track.BufferUsesStorageWrite)); err == nil {
			t.Fatalf("pass %d lost the uniform read", i)
		}
		if err := pass.End(); err != nil {
			t.Fatal(err)
		}
	}
	if got := buf.CoreBuffer().Ref.RefCount(); got != 2 {
		t.Fatalf("got %d references, want client and encoder", got)
	}
}

// Two materials share the first buffer, but only one binds the second.
// Matching the lookup slot must never hide the second buffer's lifetime
// reference or its conflict with a later storage write.
func TestMaterialCollisionTracksDistinctBindings(t *testing.T) {
	rig := newBundleTestRig(t)
	owner, pass := rig.beginPass(t, false)
	defer owner.DiscardEncoding()
	makeBuffer := func(label string) *resource.Buffer {
		return newTestResourceBuffer(t, rig.device, rig.view, 64, gputypes.BufferUsageUniform|gputypes.BufferUsageStorage, label)
	}
	shared, extra := makeBuffer("shared"), makeBuffer("extra")
	group := func(buffers ...*resource.Buffer) *resource.BindGroup {
		uses := &core.BindGroupUsages{}
		for _, buf := range buffers {
			uses.Buffers = append(uses.Buffers, core.BindGroupBufferUse{Buffer: buf.CoreBuffer(), Usage: track.BufferUsesUniform})
		}
		return resource.NewBindGroup(&resource.BindGroupInit{Layout: rebindLayout(false), BoundBuffers: buffers, Usages: uses})
	}
	a, b := group(shared), group(shared, extra)
	for range 8 {
		pass.SetBindGroup(0, a, nil)
		pass.SetBindGroup(0, b, nil)
	}
	if got := extra.CoreBuffer().Ref.RefCount(); got != 2 {
		t.Fatalf("extra buffer references = %d, want 2", got)
	}
	write := &core.BindGroupUsages{Buffers: []core.BindGroupBufferUse{{Buffer: extra.CoreBuffer(), Usage: track.BufferUsesStorageWrite}}}
	if err := pass.core.MergeBindGroup(write); err == nil {
		t.Fatal("colliding material skipped the extra uniform read")
	}
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	for _, g := range pass.merged {
		if g != nil {
			t.Fatal("ended pass retained a cached material")
		}
	}
}
