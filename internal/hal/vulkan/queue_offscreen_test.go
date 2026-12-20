//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"runtime"
	"testing"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/memory"
)

func TestWriteFreshBuffer(t *testing.T) {
	// No fence or driver is installed. A wait or a flush of coherent
	// memory would fail immediately.
	dev := &Device{nonCoherentAtomSize: 256}
	q := &Queue{device: dev}
	var data [8]byte
	var pin runtime.Pinner
	pin.Pin(&data)
	defer pin.Unpin()
	block := &memory.MemoryBlock{MappedPtr: uintptr(unsafe.Pointer(&data[0])), Size: 8, MappedSize: 8, IsCoherent: true}
	b := &Buffer{device: dev, size: 6, usage: gputypes.BufferUsageMapWrite, memory: block}
	if err := q.WriteFreshBuffer(b, 4, []byte{1, 2}); err != nil {
		t.Fatal(err)
	}
	for _, offset := range []uint64{5, ^uint64(0)} {
		if err := q.WriteFreshBuffer(b, offset, []byte{3, 4}); err == nil {
			t.Errorf("accepted write beyond logical range at %d", offset)
		}
	}
	block.IsCoherent = false
	if err := q.WriteFreshBuffer(b, 0, []byte{3}); err == nil {
		t.Error("accepted write sharing an atom with a neighboring allocation")
	}
	if data != [8]byte{4: 1, 5: 2} {
		t.Errorf("unexpected bytes %v", data)
	}
}

func TestSubmitOffscreenLeavesSwapchainsUntouched(t *testing.T) {
	device, destroyInstance := openFirstDevice(t)
	defer destroyInstance()
	defer device.Destroy()
	q := device.(*Device).queue
	// A regular submit would reject this incomplete acquire. Both active
	// and already suppressed swapchains must survive an offscreen submit.
	sc := &Swapchain{device: q.device}
	q.activateSwapchain(sc)
	defer q.deactivateSwapchain(sc)
	var last uint64
	for _, suppressed := range []bool{false, true} {
		q.SetSwapchainSuppressed(suppressed)
		enc, err := device.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
		if err != nil {
			t.Fatal(err)
		}
		if err := enc.BeginEncoding("offscreen"); err != nil {
			enc.DiscardEncoding()
			t.Fatal(err)
		}
		cmd, err := enc.EndEncoding()
		if err != nil {
			enc.DiscardEncoding()
			t.Fatal(err)
		}
		idx, err := q.SubmitOffscreen([]hal.CommandBuffer{cmd})
		if err != nil {
			device.FreeCommandBuffer(cmd)
			t.Fatal(err)
		}
		if err := device.WaitIdle(); err != nil {
			t.Fatal(err)
		}
		device.FreeCommandBuffer(cmd)
		if idx <= last || q.PollCompleted() < idx {
			t.Fatalf("invalid fence sequence %d -> %d", last, idx)
		}
		last = idx
		if q.swapchainSuppressed != suppressed || sc.broken || sc.acquireUsed {
			t.Fatal("offscreen submit affected swapchain state")
		}
		q.SetSwapchainSuppressed(false)
		if len(q.activeSwapchains) != 1 || q.activeSwapchains[0] != sc {
			t.Fatal("active swapchain was lost")
		}
	}
}
