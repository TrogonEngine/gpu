//go:build !(js && wasm)

package vulkan

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// The barriers core records between the dispatches of a batched compute pass
// (a read-write storage binding gets one before every dispatch) go into the
// command list after the dispatches it holds, so the pass is still one batch
// when it ends. Nothing is loaded in the device's commands, so no call
// reaches a driver.
func TestComputeBatchRecordsCoreBarriers(t *testing.T) {
	enc := &CommandEncoder{device: &Device{cmds: &vk.Commands{}, barrier2: true}, active: 1}
	pass := enc.BeginComputePass(&hal.ComputePassDescriptor{})
	if enc.computeBatch == vk.SingleCalls {
		t.Fatalf("single calls %v, compute batch %v", vk.SingleCalls, enc.computeBatch)
	}
	storage := hal.BufferUsageTransition{OldUsage: gputypes.BufferUsageStorage, NewUsage: gputypes.BufferUsageStorage}
	image := hal.TextureUsageTransition{OldUsage: gputypes.TextureUsageStorageBinding, NewUsage: gputypes.TextureUsageStorageBinding}
	for range 3 {
		pass.Dispatch(1, 1, 1)
		enc.TransitionBuffers([]hal.BufferBarrier{{Buffer: &Buffer{handle: 2}, Usage: storage}})
		if enc.held.Pending() == vk.SingleCalls || enc.held.Holding() == vk.SingleCalls {
			t.Fatalf("unexpected recording state after buffer barrier, single calls %v", vk.SingleCalls)
		}
		enc.TransitionTextures([]hal.TextureBarrier{{Texture: &Texture{handle: 3, format: gputypes.TextureFormatRGBA8Unorm}, Usage: image}})
		if enc.held.Pending() == vk.SingleCalls || enc.held.Holding() == vk.SingleCalls {
			t.Fatalf("unexpected recording state after texture barrier, single calls %v", vk.SingleCalls)
		}
	}
	pass.End()
	if enc.computeBatch || enc.held.Pending() || enc.held.Holding() {
		t.Error("compute pass End left the list batching or holding calls")
	}
}

func TestStorageOnlyBarriers(t *testing.T) {
	storage := hal.BufferBarrier{Buffer: &Buffer{handle: 2}, Usage: hal.BufferUsageTransition{
		OldUsage: gputypes.BufferUsageStorage, NewUsage: gputypes.BufferUsageStorage,
	}}
	if !storageOnlyBarriers([]hal.BufferBarrier{storage, storage}) {
		t.Fatal("storage dependencies should qualify")
	}
	for _, other := range []hal.BufferBarrier{
		{Usage: storage.Usage},
		{Buffer: &Buffer{}, Usage: storage.Usage},
		{Buffer: storage.Buffer, Usage: hal.BufferUsageTransition{OldUsage: gputypes.BufferUsageCopyDst, NewUsage: gputypes.BufferUsageStorage}},
		{Buffer: storage.Buffer, Usage: hal.BufferUsageTransition{OldUsage: gputypes.BufferUsageStorage, NewUsage: gputypes.BufferUsageIndirect}},
	} {
		if storageOnlyBarriers([]hal.BufferBarrier{storage, other}) {
			t.Fatalf("unexpected merge for %+v", other)
		}
	}
}

func TestSubmitScratchReusesAndSpills(t *testing.T) {
	var s submitScratch
	for _, n := range []uint32{2, 4, 12, 1, 5} {
		waits, signals := s.values(n-1, n, 42)
		if len(waits) != int(n-1) || len(signals) != int(n) || signals[n-1] != 42 {
			t.Fatal("unexpected timeline values")
		}
		for i := range waits {
			if waits[i] != 0 || signals[i] != 0 {
				t.Fatal("stale timeline signal on a binary semaphore")
			}
		}
		cmds := make([]hal.CommandBuffer, n)
		for i := range cmds {
			cmds[i] = &CommandBuffer{handle: vk.CommandBuffer(i + 1)}
		}
		got, err := s.handles(cmds)
		if err != nil || len(got) != len(cmds) {
			t.Fatalf("handles = %v, err = %v", got, err)
		}
		for i, h := range got {
			if h != vk.CommandBuffer(i+1) {
				t.Fatal("submission order changed")
			}
		}
	}
}

func TestIndirectValidationBatch(t *testing.T) {
	enc := &CommandEncoder{device: &Device{cmds: &vk.Commands{}, barrier2: true}, active: 1}
	pass := enc.BeginComputePass(nil).(*ComputePassEncoder)
	validate := func() bool {
		return pass.TryBatchIndirectValidation(&ComputePipeline{handle: 2}, &BindGroup{handle: 3}, &BindGroup{handle: 4}, &Buffer{handle: 5})
	}
	if vk.SingleCalls {
		if validate() || enc.computeBatch || enc.held != nil || pass.pipeline != nil {
			t.Fatal("immediate validation unexpectedly recorded commands")
		}
		pass.End()
		return
	}
	pass.endTimestamp.pool = 1
	if validate() || enc.held.Pending() || pass.pipeline != nil {
		t.Fatal("timestamp fallback changed recording state")
	}
	pass.endTimestamp.pool = 0
	if !validate() || !enc.held.Pending() || !enc.held.Holding() {
		t.Fatal("validation did not stay in the active batch")
	}
	pass.End()
	if enc.computeBatch || enc.held.Pending() || enc.held.Holding() {
		t.Fatal("validation commands survived pass end")
	}
	enc.device.barrier2 = false
	pass = enc.BeginComputePass(nil).(*ComputePassEncoder)
	if validate() || enc.held.Pending() || pass.pipeline != nil {
		t.Fatal("non-batched fallback changed recording state")
	}
	pass.End()
}
