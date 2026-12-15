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
	if !enc.computeBatch {
		t.Fatal("compute pass on a synchronization2 device is not batched")
	}
	storage := hal.BufferUsageTransition{OldUsage: gputypes.BufferUsageStorage, NewUsage: gputypes.BufferUsageStorage}
	image := hal.TextureUsageTransition{OldUsage: gputypes.TextureUsageStorageBinding, NewUsage: gputypes.TextureUsageStorageBinding}
	for range 3 {
		pass.Dispatch(1, 1, 1)
		enc.TransitionBuffers([]hal.BufferBarrier{{Buffer: &Buffer{handle: 2}, Usage: storage}})
		if !enc.held.Pending() {
			t.Fatal("a buffer barrier made the calls the compute pass had recorded")
		}
		enc.TransitionTextures([]hal.TextureBarrier{{Texture: &Texture{handle: 3, format: gputypes.TextureFormatRGBA8Unorm}, Usage: image}})
		if !enc.held.Pending() {
			t.Fatal("a texture barrier made the calls the compute pass had recorded")
		}
	}
	pass.End()
	if enc.computeBatch || enc.held.Pending() || enc.held.Holding() {
		t.Error("compute pass End left the list batching or holding calls")
	}
}
