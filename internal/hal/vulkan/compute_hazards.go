//go:build !(js && wasm)

package vulkan

import (
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/computehazard"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// beforeDispatch records a global memory barrier before a dispatch that may
// depend on an earlier dispatch of the pass (VAL-008, computehazard). An
// indirect dispatch's barrier also orders the writes before the read of its
// arguments.
func (e *ComputePassEncoder) beforeDispatch(indirect vk.Buffer) {
	enc := e.encoder
	if !enc.hazards.Conflicts(uint64(indirect)) {
		return
	}
	stages := vk.PipelineStageFlags(vk.PipelineStageComputeShaderBit)
	access := vk.AccessFlags(vk.AccessShaderReadBit | vk.AccessShaderWriteBit)
	if indirect != 0 {
		stages |= vk.PipelineStageFlags(vk.PipelineStageDrawIndirectBit)
		access |= vk.AccessFlags(vk.AccessIndirectCommandReadBit)
	}
	enc.computeMemoryBarrier(stages, access)
	enc.hazards.Fenced()
}

// afterDispatch records the access of the dispatch just recorded and, in a
// batched pass, makes the recorded calls every few chunks, so that a pass
// of thousands of dispatches does not hold megabytes of them.
func (e *ComputePassEncoder) afterDispatch(indirect vk.Buffer) {
	enc := e.encoder
	enc.hazards.Dispatched(uint64(indirect))
	if enc.computeBatch && enc.held.Chunks() >= computeBatchChunks {
		enc.flushHeld()
	}
}

// fenceComputeForTransition records the barrier a compute pass owes before
// a buffer or texture barrier core records between its dispatches: core
// fences only the resources it names, and the global barrier keeps every
// other dispatch write ordered as well. Core's storage-to-storage buffer
// barriers then widen it in place (transitionBuffers), so a pass that
// reuses one read-write binding gets one barrier per dispatch, as before.
func (e *CommandEncoder) fenceComputeForTransition() {
	if !e.hazards.Pending() {
		return
	}
	e.computeMemoryBarrier(
		vk.PipelineStageFlags(vk.PipelineStageComputeShaderBit),
		vk.AccessFlags(vk.AccessShaderReadBit|vk.AccessShaderWriteBit),
	)
	e.hazards.Fenced()
}

// uncoveredBuffers returns the barriers core records between the dispatches
// of a compute pass without the storage-to-storage ones the barriers
// recorded since cover (computehazard.Tracker.Covered), and notes the rest.
// The result shares the encoder's scratch list.
func (e *CommandEncoder) uncoveredBuffers(barriers []hal.BufferBarrier) []hal.BufferBarrier {
	kept := e.keptBuffers[:0]
	for _, b := range barriers {
		buf, ok := b.Buffer.(*Buffer)
		if !ok || buf == nil || buf.handle == 0 {
			kept = append(kept, b) // transitionBuffers warns
			continue
		}
		h := uint64(buf.handle)
		if b.Usage.OldUsage == gputypes.BufferUsageStorage && b.Usage.NewUsage == gputypes.BufferUsageStorage && e.hazards.Covered(h) {
			continue
		}
		e.hazards.Recorded(h)
		kept = append(kept, b)
	}
	e.keptBuffers = kept
	return kept
}

// newBindGroupAccess derives what a dispatch with a bind group bound may
// read and write from its entries and the compute access of its layout's
// bindings.
func newBindGroupAccess(entries []gputypes.BindGroupEntry, kinds map[uint32]computehazard.Kind) computehazard.Access {
	var a computehazard.Access
	if len(kinds) == 0 {
		return a
	}
	for _, entry := range entries {
		if kind, ok := kinds[entry.Binding]; ok {
			a.Add(kind, entry.Resource)
		}
	}
	return a
}
