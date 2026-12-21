//go:build !(js && wasm)

package encoder

import (
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/resource"
)

// The recording pass and encoder of the bundle rig also record debug markers
// and occlusion queries, in the same call list.

func (p *bundleTestRenderPass) BeginDebugMarker(label string) {
	p.calls = append(p.calls, "Push("+label+")")
}

func (p *bundleTestRenderPass) EndDebugMarker() { p.calls = append(p.calls, "Pop") }

func (p *bundleTestRenderPass) InsertDebugMarker(label string) {
	p.calls = append(p.calls, "Insert("+label+")")
}

func (p *bundleTestRenderPass) BeginOcclusionQuery(index uint32) {
	p.calls = append(p.calls, fmt.Sprintf("BeginOcclusionQuery(%d)", index))
}

func (p *bundleTestRenderPass) EndOcclusionQuery(index uint32) {
	p.calls = append(p.calls, fmt.Sprintf("EndOcclusionQuery(%d)", index))
}

func (e *bundleTestCommandEncoder) BeginDebugMarker(label string) {
	e.pass.calls = append(e.pass.calls, "encoder Push("+label+")")
}

func (e *bundleTestCommandEncoder) EndDebugMarker() {
	e.pass.calls = append(e.pass.calls, "encoder Pop")
}

func (e *bundleTestCommandEncoder) InsertDebugMarker(label string) {
	e.pass.calls = append(e.pass.calls, "encoder Insert("+label+")")
}

// bundleTestComputePass records the debug markers of a compute pass in the
// rig's call list.
type bundleTestComputePass struct {
	hal.ComputePassEncoder
	calls *[]string
}

func (p *bundleTestComputePass) End() {}

func (p *bundleTestComputePass) BeginDebugMarker(label string) {
	*p.calls = append(*p.calls, "compute Push("+label+")")
}

func (p *bundleTestComputePass) EndDebugMarker() { *p.calls = append(*p.calls, "compute Pop") }

func (p *bundleTestComputePass) InsertDebugMarker(label string) {
	*p.calls = append(*p.calls, "compute Insert("+label+")")
}

func (e *bundleTestCommandEncoder) BeginComputePass(*hal.ComputePassDescriptor) hal.ComputePassEncoder {
	return &bundleTestComputePass{calls: &e.pass.calls}
}

// testHALQuerySet is a HAL query set.
type testHALQuerySet struct{ hal.QuerySet }

func (testHALQuerySet) Destroy() {}

func (bundleTestHALDevice) DestroyQuerySet(hal.QuerySet) {}

func (r *bundleTestRig) occlusionSet(count uint32) *resource.QuerySet {
	return resource.NewQuerySet(core.NewQuerySet(testHALQuerySet{}, r.device, hal.QueryTypeOcclusion, count, "occlusion"), r.view)
}

func TestRenderBundleDebugMarkers(t *testing.T) {
	rig := newBundleTestRig(t)
	enc := rig.encoder(t, nil)
	enc.PushDebugGroup("bundle")
	enc.InsertDebugMarker("inside")
	enc.PopDebugGroup()
	bundle, err := enc.Finish(nil)
	if err != nil {
		t.Fatalf("Finish() error = %v", err)
	}
	encoder, pass := rig.beginPass(t, true)
	pass.ExecuteBundles(bundle)
	_ = pass.End()
	if _, err := encoder.Finish(); err != nil {
		t.Fatalf("CommandEncoder.Finish() error = %v", err)
	}
	want := []string{"Push(bundle)", "Insert(inside)", "Pop"}
	if !slices.Equal(rig.pass.calls, want) {
		t.Fatalf("backend calls = %q, want %q", rig.pass.calls, want)
	}
}

func TestRenderBundleDebugGroupsUnbalanced(t *testing.T) {
	rig := newBundleTestRig(t)
	tests := []struct {
		name   string
		record func(e *RenderBundleEncoder)
		want   error
	}{
		{"pop without push", func(e *RenderBundleEncoder) { e.PopDebugGroup() }, core.ErrDebugGroupUnderflow},
		{"push without pop", func(e *RenderBundleEncoder) { e.PushDebugGroup("open") }, core.ErrDebugGroupOpen},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			enc := rig.encoder(t, nil)
			tt.record(enc)
			bundle, err := enc.Finish(nil)
			if bundle != nil || !errors.Is(err, tt.want) {
				t.Fatalf("Finish() = (%v, %v), want %v", bundle, err, tt.want)
			}
		})
	}
}

func TestEncoderDebugMarkersAndOcclusion(t *testing.T) {
	rig := newBundleTestRig(t)
	coreEncoder, err := rig.device.CreateCommandEncoder("markers")
	if err != nil {
		t.Fatalf("CreateCommandEncoder() error = %v", err)
	}
	encoder := &CommandEncoder{core: coreEncoder}
	set := rig.occlusionSet(2)
	encoder.PushDebugGroup("frame")
	encoder.InsertDebugMarker("start")
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{OcclusionQuerySet: set})
	if err != nil {
		t.Fatalf("BeginRenderPass() error = %v", err)
	}
	pass.PushDebugGroup("draws")
	pass.BeginOcclusionQuery(1)
	pass.EndOcclusionQuery()
	pass.InsertDebugMarker("done")
	pass.PopDebugGroup()
	if err := pass.End(); err != nil {
		t.Fatalf("End() error = %v", err)
	}
	encoder.PopDebugGroup()
	if _, seen := encoder.usedQuerySets[set]; !seen {
		t.Fatal("the pass's occlusion query set is not tracked")
	}
	if _, err := encoder.Finish(); err != nil {
		t.Fatalf("Finish() error = %v", err)
	}
	want := []string{
		"encoder Push(frame)", "encoder Insert(start)",
		"Push(draws)", "BeginOcclusionQuery(1)", "EndOcclusionQuery(1)", "Insert(done)", "Pop",
		"encoder Pop",
	}
	if !slices.Equal(rig.pass.calls, want) {
		t.Fatalf("backend calls =\n%q\nwant\n%q", rig.pass.calls, want)
	}

	// A released encoder ignores debug commands.
	released := &CommandEncoder{released: true}
	released.PushDebugGroup("x")
	released.PopDebugGroup()
	released.InsertDebugMarker("x")
}

func TestBeginRenderPassReleasedOcclusionSet(t *testing.T) {
	rig := newBundleTestRig(t)
	coreEncoder, err := rig.device.CreateCommandEncoder("released")
	if err != nil {
		t.Fatalf("CreateCommandEncoder() error = %v", err)
	}
	encoder := &CommandEncoder{core: coreEncoder}
	set := rig.occlusionSet(1)
	set.Release()
	if err := validateRenderPassTextureViews(&RenderPassDescriptor{OcclusionQuerySet: set}); !errors.Is(err, core.ErrReleased) {
		t.Fatalf("validateRenderPassTextureViews() = %v, want ErrReleased", err)
	}
	if _, err := encoder.BeginRenderPass(&RenderPassDescriptor{OcclusionQuerySet: set}); !errors.Is(err, core.ErrReleased) {
		t.Fatalf("BeginRenderPass() = %v, want ErrReleased", err)
	}
}

func TestComputePassDebugMarkersDelegate(t *testing.T) {
	rig := newBundleTestRig(t)
	coreEncoder, err := rig.device.CreateCommandEncoder("compute")
	if err != nil {
		t.Fatalf("CreateCommandEncoder() error = %v", err)
	}
	encoder := &CommandEncoder{core: coreEncoder}
	pass, err := encoder.BeginComputePass(nil)
	if err != nil {
		t.Fatalf("BeginComputePass() error = %v", err)
	}
	pass.PushDebugGroup("compute")
	pass.InsertDebugMarker("dispatch")
	pass.PopDebugGroup()
	if err := pass.End(); err != nil {
		t.Fatalf("End() error = %v", err)
	}
	want := []string{"compute Push(compute)", "compute Insert(dispatch)", "compute Pop"}
	if !slices.Equal(rig.pass.calls, want) {
		t.Fatalf("backend calls = %q, want %q", rig.pass.calls, want)
	}
}
