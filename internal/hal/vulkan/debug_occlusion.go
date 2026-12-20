//go:build !(js && wasm)

package vulkan

import (
	"slices"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// Debug groups and markers go into the command buffer as VK_EXT_debug_utils
// labels when the instance enabled the extension (InstanceFlagsDebug with the
// validation layer present, see api.go); otherwise they record nothing.
//
// Occlusion queries are vkCmdBeginQuery/vkCmdEndQuery on the pass's
// VK_QUERY_TYPE_OCCLUSION pool. A query must be reset before it is begun, and
// vkCmdResetQueryPool cannot be recorded inside a render pass instance
// (VUID-vkCmdResetQueryPool-renderpass), so the pass is held in the command
// list (vk.CmdList) until it ends and the queries it began are reset ahead of
// it, as Rust wgpu-core does with its pending query resets: by
// ReleaseRenderPass when core holds the pass, else by the pass's End. Only
// the queries the pass wrote are reset, so the results of other queries of
// the set, written by an earlier pass and not resolved yet, are kept.

// occlusionResets is the occlusion query state of the pass being recorded.
type occlusionResets struct {
	// pool is the pass's occlusion query pool, zero when it has none.
	pool vk.QueryPool
	// queries are the queries the pass began, to reset ahead of it.
	queries []uint32
	// selfHeld is true when the encoder holds the pass for its queries
	// alone: core did not ask to hold it, so End releases it.
	selfHeld bool
}

// beginOcclusion starts the occlusion state of a pass whose commands go
// through rec. A pass with an occlusion query set is held: by core
// (rec already holding), or here.
func (e *CommandEncoder) beginOcclusion(set hal.QuerySet, rec *vk.CmdList) {
	e.occlusion.queries = e.occlusion.queries[:0]
	e.occlusion.pool, e.occlusion.selfHeld = 0, false
	qs, ok := set.(*QuerySet)
	if !ok || qs == nil || qs.pool == 0 || qs.queryType != hal.QueryTypeOcclusion {
		return
	}
	e.occlusion.pool = qs.pool
	if !rec.Holding() {
		rec.SetHold(true)
		e.occlusion.selfHeld = true
	}
}

// resetOcclusionQueries resets the queries the held pass began, straight
// into the command buffer and so ahead of the pass, and forgets them.
// Consecutive queries are reset with one call.
func (e *CommandEncoder) resetOcclusionQueries() {
	o := &e.occlusion
	if o.pool != 0 && e.active != 0 && len(o.queries) > 0 {
		slices.Sort(o.queries)
		first, count := o.queries[0], uint32(1)
		for _, q := range o.queries[1:] {
			if q == first+count {
				count++
				continue
			}
			e.device.cmds.CmdResetQueryPool(e.active, o.pool, first, count)
			first, count = q, 1
		}
		e.device.cmds.CmdResetQueryPool(e.active, o.pool, first, count)
	}
	o.queries = o.queries[:0]
	o.pool = 0
}

// endOcclusion is the end of a pass: a pass the encoder held for its queries
// is released here, its queries reset ahead of it. A pass core holds keeps
// its state for ReleaseRenderPass.
func (e *CommandEncoder) endOcclusion() {
	if !e.occlusion.selfHeld {
		return
	}
	e.occlusion.selfHeld = false
	if e.held != nil {
		e.held.SetHold(false)
	}
	e.resetOcclusionQueries()
	e.flushHeld()
}

// BeginOcclusionQuery begins query index of the pass's occlusion pool.
// Without VK_QUERY_CONTROL_PRECISE_BIT the result is non-zero when any sample
// passed, which is what WebGPU asks of it.
func (e *RenderPassEncoder) BeginOcclusionQuery(index uint32) {
	enc := e.encoder
	if enc == nil || enc.active == 0 || enc.occlusion.pool == 0 || !e.begun {
		return
	}
	enc.occlusion.queries = append(enc.occlusion.queries, index)
	enc.rec().BeginQuery(enc.active, enc.occlusion.pool, index, 0)
}

// EndOcclusionQuery ends query index of the pass's occlusion pool.
func (e *RenderPassEncoder) EndOcclusionQuery(index uint32) {
	enc := e.encoder
	if enc == nil || enc.active == 0 || enc.occlusion.pool == 0 || !e.begun {
		return
	}
	enc.rec().EndQuery(enc.active, enc.occlusion.pool, index)
}

// labels reports whether debug labels can be recorded into the active
// command buffer.
func (e *CommandEncoder) labels() bool {
	return e != nil && e.active != 0 && e.device != nil && e.device.cmds.HasDebugLabels()
}

// BeginDebugMarker opens a debug label region (vkCmdBeginDebugUtilsLabelEXT).
func (e *CommandEncoder) BeginDebugMarker(label string) {
	if e.labels() {
		e.flushHeld()
		e.rec().BeginDebugLabel(e.active, label)
	}
}

// EndDebugMarker closes the debug label region opened last.
func (e *CommandEncoder) EndDebugMarker() {
	if e.labels() {
		e.flushHeld()
		e.rec().EndDebugLabel(e.active)
	}
}

// InsertDebugMarker inserts a debug label (vkCmdInsertDebugUtilsLabelEXT).
func (e *CommandEncoder) InsertDebugMarker(label string) {
	if e.labels() {
		e.flushHeld()
		e.rec().InsertDebugLabel(e.active, label)
	}
}

// BeginDebugMarker opens a debug label region in the pass.
func (e *RenderPassEncoder) BeginDebugMarker(label string) {
	if e.encoder.labels() {
		e.encoder.rec().BeginDebugLabel(e.encoder.active, label)
	}
}

// EndDebugMarker closes the debug label region opened last in the pass.
func (e *RenderPassEncoder) EndDebugMarker() {
	if e.encoder.labels() {
		e.encoder.rec().EndDebugLabel(e.encoder.active)
	}
}

// InsertDebugMarker inserts a debug label in the pass.
func (e *RenderPassEncoder) InsertDebugMarker(label string) {
	if e.encoder.labels() {
		e.encoder.rec().InsertDebugLabel(e.encoder.active, label)
	}
}

// BeginDebugMarker opens a debug label region in the pass. In a batched
// compute pass the label goes into the command list with the dispatches.
func (e *ComputePassEncoder) BeginDebugMarker(label string) {
	if e.encoder.labels() {
		e.encoder.rec().BeginDebugLabel(e.encoder.active, label)
	}
}

// EndDebugMarker closes the debug label region opened last in the pass.
func (e *ComputePassEncoder) EndDebugMarker() {
	if e.encoder.labels() {
		e.encoder.rec().EndDebugLabel(e.encoder.active)
	}
}

// InsertDebugMarker inserts a debug label in the pass.
func (e *ComputePassEncoder) InsertDebugMarker(label string) {
	if e.encoder.labels() {
		e.encoder.rec().InsertDebugLabel(e.encoder.active, label)
	}
}
