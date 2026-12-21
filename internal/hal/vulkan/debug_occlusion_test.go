//go:build !(js && wasm)

package vulkan

import (
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// The occlusion queries of a pass are reset ahead of it, which needs the pass
// held until it ends. Nothing is loaded in the device's commands, so no call
// reaches a driver.

func newOcclusionEncoder() *CommandEncoder {
	return &CommandEncoder{device: &Device{cmds: &vk.Commands{}}, active: 1}
}

// A pass core does not hold is held by the encoder for its queries and
// released by End.
func TestOcclusionSelfHeldPass(t *testing.T) {
	enc := newOcclusionEncoder()
	set := &QuerySet{pool: 9, queryType: hal.QueryTypeOcclusion, count: 8}
	rec := enc.rec()
	enc.beginOcclusion(set, rec)
	if !rec.Holding() || !enc.occlusion.selfHeld || enc.occlusion.pool != 9 {
		t.Fatalf("pass with occlusion queries not held: holding %v, state %+v", rec.Holding(), enc.occlusion)
	}
	pass := &RenderPassEncoder{encoder: enc, begun: true}
	for _, q := range []uint32{5, 0, 1, 2, 7} {
		pass.BeginOcclusionQuery(q)
		pass.EndOcclusionQuery(q)
	}
	if !rec.Pending() {
		t.Fatal("the held pass recorded no query")
	}
	if len(enc.occlusion.queries) != 5 {
		t.Fatalf("queries to reset = %v, want 5", enc.occlusion.queries)
	}
	enc.endOcclusion()
	if rec.Holding() || rec.Pending() || enc.occlusion.selfHeld {
		t.Fatal("End left the pass held")
	}
	if len(enc.occlusion.queries) != 0 || enc.occlusion.pool != 0 {
		t.Fatalf("End left occlusion state %+v", enc.occlusion)
	}
}

// A pass core holds keeps its queries for ReleaseRenderPass.
func TestOcclusionCoreHeldPass(t *testing.T) {
	enc := newOcclusionEncoder()
	set := &QuerySet{pool: 9, queryType: hal.QueryTypeOcclusion, count: 4}
	rec := enc.rec()
	rec.SetHold(true)
	enc.beginOcclusion(set, rec)
	if enc.occlusion.selfHeld {
		t.Fatal("the encoder holds a pass core holds")
	}
	pass := &RenderPassEncoder{encoder: enc, begun: true}
	pass.BeginOcclusionQuery(3)
	pass.EndOcclusionQuery(3)
	enc.endOcclusion()
	if !rec.Holding() || len(enc.occlusion.queries) != 1 {
		t.Fatal("End released a pass core holds")
	}
	enc.ReleaseRenderPass(nil, nil)
	if rec.Holding() || rec.Pending() || len(enc.occlusion.queries) != 0 || enc.occlusion.pool != 0 {
		t.Fatalf("ReleaseRenderPass left holding %v, state %+v", rec.Holding(), enc.occlusion)
	}
}

// A pass without an occlusion query set, or with another kind of set,
// records no query and is not held for one.
func TestOcclusionWithoutSet(t *testing.T) {
	for _, set := range []hal.QuerySet{nil, &QuerySet{pool: 9, queryType: hal.QueryTypeTimestamp, count: 4}, &QuerySet{}} {
		enc := newOcclusionEncoder()
		rec := enc.rec()
		enc.beginOcclusion(set, rec)
		if rec.Holding() || enc.occlusion.pool != 0 {
			t.Fatalf("set %v: pass held for occlusion queries", set)
		}
		pass := &RenderPassEncoder{encoder: enc, begun: true}
		pass.BeginOcclusionQuery(0)
		pass.EndOcclusionQuery(0)
		if rec.Pending() || len(enc.occlusion.queries) != 0 {
			t.Fatalf("set %v: query recorded", set)
		}
	}
	// A pass that did not begin records nothing either.
	enc := newOcclusionEncoder()
	enc.beginOcclusion(&QuerySet{pool: 9, queryType: hal.QueryTypeOcclusion, count: 4}, enc.rec())
	pass := &RenderPassEncoder{encoder: enc}
	pass.BeginOcclusionQuery(0)
	pass.EndOcclusionQuery(0)
	if enc.held.Pending() {
		t.Fatal("a pass that did not begin recorded a query")
	}
}

// Debug markers need the label functions; without them nothing is recorded.
func TestDebugMarkersWithoutLabels(t *testing.T) {
	enc := newOcclusionEncoder()
	rec := enc.rec()
	rec.SetHold(true)
	enc.BeginDebugMarker("a")
	enc.InsertDebugMarker("b")
	enc.EndDebugMarker()
	render := &RenderPassEncoder{encoder: enc}
	render.BeginDebugMarker("a")
	render.InsertDebugMarker("b")
	render.EndDebugMarker()
	compute := &ComputePassEncoder{encoder: enc}
	compute.BeginDebugMarker("a")
	compute.InsertDebugMarker("b")
	compute.EndDebugMarker()
	if rec.Pending() {
		t.Fatal("labels recorded without VK_EXT_debug_utils")
	}
	var nilEncoder *CommandEncoder
	if nilEncoder.labels() {
		t.Fatal("a nil encoder records labels")
	}
}
