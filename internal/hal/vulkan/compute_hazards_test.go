//go:build !(js && wasm)

package vulkan

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/computehazard"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

func TestNewBindGroupAccess(t *testing.T) {
	kinds := map[uint32]computehazard.Kind{0: computehazard.Write, 1: computehazard.Read}
	entries := []gputypes.BindGroupEntry{
		{Binding: 0, Resource: gputypes.BufferBinding{Buffer: 10}},
		{Binding: 1, Resource: gputypes.TextureViewBinding{TextureView: 11}},
		{Binding: 2, Resource: gputypes.BufferBinding{Buffer: 12}}, // not visible to compute
	}
	got := newBindGroupAccess(entries, kinds)
	if len(got.Writes) != 1 || got.Writes[0] != 10 || got.Reads != nil || !got.TexReads || got.TexWrites {
		t.Fatalf("newBindGroupAccess = %+v", got)
	}
	if got := newBindGroupAccess(entries, nil); got.Writes != nil || got.Reads != nil || got.TexReads {
		t.Fatalf("a layout no compute shader reaches gave access %+v", got)
	}
}

// The encoder records the access of each dispatch, fences it before a
// dispatch that depends on it and before a barrier core records, drops the
// core barriers the fences cover, and starts each pass empty. Nothing is loaded in the device's commands, so no call
// reaches a driver.
func TestComputePassDispatchBarriers(t *testing.T) {
	for _, barrier2 := range []bool{true, false} {
		enc := &CommandEncoder{device: &Device{cmds: &vk.Commands{}, barrier2: barrier2}, active: 1}
		pass := enc.BeginComputePass(nil).(*ComputePassEncoder)
		pass.SetPipeline(&ComputePipeline{handle: 2})
		a := &BindGroup{handle: 3, access: computehazard.Access{Writes: []uint64{10}}}
		b := &BindGroup{handle: 4, access: computehazard.Access{Writes: []uint64{11}}}
		// written reports, with group 0 unbound, whether a dispatch wrote
		// buf since the last barrier.
		written := func(buf uint64) bool {
			enc.hazards.Bind(0, nil)
			return enc.hazards.Conflicts(buf)
		}

		pass.SetBindGroup(0, a, nil)
		pass.Dispatch(1, 1, 1)
		pass.SetBindGroup(0, b, nil)
		pass.Dispatch(1, 1, 1)
		if !written(10) || !written(11) {
			t.Fatalf("barrier2=%v: independent dispatches were fenced", barrier2)
		}
		pass.SetBindGroup(0, a, nil)
		pass.Dispatch(1, 1, 1)
		if !written(10) || written(11) {
			t.Fatalf("barrier2=%v: a dependent dispatch was not fenced", barrier2)
		}
		pass.SetBindGroup(0, b, nil)
		pass.DispatchIndirect(&Buffer{handle: 10}, 0)
		if written(10) || !written(11) {
			t.Fatalf("barrier2=%v: an indirect dispatch reading a written buffer was not fenced", barrier2)
		}
		pass.SetBindGroup(0, b, nil)

		storage := hal.BufferUsageTransition{OldUsage: gputypes.BufferUsageStorage, NewUsage: gputypes.BufferUsageStorage}
		enc.TransitionBuffers([]hal.BufferBarrier{{Buffer: &Buffer{handle: 10}, Usage: storage}})
		if enc.hazards.Pending() {
			t.Fatalf("barrier2=%v: a core barrier left dispatch writes unfenced", barrier2)
		}
		if barrier2 && enc.held.ExtendMemoryBarrier2(enc.active, 0, 0) == vk.SingleCalls {
			t.Fatalf("unexpected deferred storage barrier, single calls %v", vk.SingleCalls)
		}
		pass.Dispatch(1, 1, 1)
		// Buffer 10 had a barrier in the pass and no dispatch touched it
		// since: core's next storage barrier for it orders nothing new.
		enc.TransitionBuffers([]hal.BufferBarrier{{Buffer: &Buffer{handle: 10}, Usage: storage}})
		if !enc.hazards.Pending() {
			t.Fatalf("barrier2=%v: a covered core barrier was recorded", barrier2)
		}
		enc.TransitionBuffers([]hal.BufferBarrier{
			{Buffer: &Buffer{handle: 10}, Usage: storage},
			{Buffer: &Buffer{handle: 11}, Usage: storage},
		})
		if enc.hazards.Pending() || len(enc.keptBuffers) != 1 {
			t.Fatalf("barrier2=%v: core's barrier for a buffer written since the last barrier was dropped", barrier2)
		}
		pass.Dispatch(1, 1, 1)
		image := hal.TextureUsageTransition{OldUsage: gputypes.TextureUsageStorageBinding, NewUsage: gputypes.TextureUsageStorageBinding}
		enc.TransitionTextures([]hal.TextureBarrier{{Texture: &Texture{handle: 5, format: gputypes.TextureFormatRGBA8Unorm}, Usage: image}})
		if enc.hazards.Pending() {
			t.Fatalf("barrier2=%v: a core texture barrier left dispatch writes unfenced", barrier2)
		}
		pass.Dispatch(1, 1, 1)
		pass.End()
		if enc.hazards.Pending() || enc.hazards.Active() {
			t.Fatalf("barrier2=%v: End left the pass's state", barrier2)
		}
		// Outside a pass every barrier is recorded, unfiltered.
		enc.keptBuffers = nil
		enc.TransitionBuffers([]hal.BufferBarrier{{Buffer: &Buffer{handle: 10}, Usage: storage}})
		if enc.keptBuffers != nil {
			t.Fatalf("barrier2=%v: a barrier outside a pass was filtered", barrier2)
		}

		enc.BeginComputePass(nil)
		if enc.hazards.Pending() || enc.hazards.Covered(10) {
			t.Fatalf("barrier2=%v: a new pass inherited the last one's state", barrier2)
		}
		// A barrier for an invalid buffer is kept, for transitionBuffers to
		// warn about.
		enc.TransitionBuffers([]hal.BufferBarrier{{Buffer: &Buffer{}, Usage: storage}})
		if len(enc.keptBuffers) != 1 {
			t.Fatalf("barrier2=%v: a barrier for an invalid buffer was dropped", barrier2)
		}
		enc.DiscardEncoding()
		if enc.hazards.Active() {
			t.Fatalf("barrier2=%v: a discarded recording left its pass active", barrier2)
		}
	}
}
