//go:build trogonnative && trogonwords && !android && (amd64 || arm64)

package vk

import (
	"runtime"
	"runtime/native"
	"sync"
	"testing"
	"unsafe"
)

// These callbacks only inspect native arguments after stack growth and GC.
// Publishing each once avoids exhausting the permanent callback table.
var statusWordProbe = sync.OnceValue(func() unsafe.Pointer {
	pc := native.NewCallback(func(device, handle uintptr) int32 {
		stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
		runtime.GC()
		if device != 1<<54+19 || handle != 1<<46+33 {
			return 123
		}
		return -71
	})
	return *(*unsafe.Pointer)(unsafe.Pointer(&pc))
})

var barrierWordProbe = sync.OnceValue(func() unsafe.Pointer {
	pc := native.NewCallback(func(cb uintptr, src, dst, flags, n uint32, mem *MemoryBarrier, nb uint32, buf *BufferMemoryBarrier, ni uint32, img *ImageMemoryBarrier) {
		stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
		runtime.GC()
		if cb == 1<<54+9 && src == 2 && dst == 3 && flags == 4 && n == 5 && mem.SrcAccessMask == 6 && nb == 7 && buf.Offset == 1<<45+8 && ni == 0x80000009 && img.Image == 1<<48+10 {
			img.DstQueueFamilyIndex = 77
		}
	})
	return *(*unsafe.Pointer)(unsafe.Pointer(&pc))
})

func TestTrogonWordCalls(t *testing.T) {
	var c Commands
	if !useWordCalls || c.GetFenceStatus(1, 2) != ErrorInitializationFailed || c.GetEventStatus(1, 2) != ErrorInitializationFailed {
		t.Fatal("missing status entry")
	}
	c.CmdBindPipeline(1, 0, 2)
	c.CmdPipelineBarrier(1, 2, 3, 4, 0, nil, 0, nil, 0, nil)
	c.getEventStatus = statusWordProbe()
	c.getFenceStatus = c.getEventStatus
	if got := c.GetEventStatus(1<<54+19, 1<<46+33); got != -71 {
		t.Fatal(got)
	}
	if got := c.GetFenceStatus(1<<54+19, 1<<46+33); got != -71 {
		t.Fatal(got)
	}
	c.cmdPipelineBarrier = barrierWordProbe()
	var m MemoryBarrier
	m.SrcAccessMask = 6
	buf := BufferMemoryBarrier{Offset: 1<<45 + 8}
	img := ImageMemoryBarrier{Image: 1<<48 + 10}
	c.CmdPipelineBarrier(1<<54+9, 2, 3, 4, 5, &m, 7, &buf, 0x80000009, &img)
	if img.DstQueueFamilyIndex != 77 {
		t.Fatal("lost argument or write through the tenth argument")
	}
	pc := indexedProbe()
	c.cmdDrawIndexed = *(*unsafe.Pointer)(unsafe.Pointer(&pc))
	indexedReceived = [6]int64{}
	c.CmdDrawIndexed(1<<54+9, 0xffffffff, 2, 3, -135, 0x80000001)
	if indexedReceived != [6]int64{1<<54 + 9, 0xffffffff, 2, 3, -135, 0x80000001} {
		t.Fatal(indexedReceived)
	}
}

var acquireWordProbe = sync.OnceValue(func() unsafe.Pointer {
	pc := native.NewCallback(func(device, swap, timeout, semaphore, fence uintptr, index *uint32) int32 {
		stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
		runtime.GC()
		if device != 17 || swap != 1<<55+2 || timeout != ^uintptr(0) || semaphore != 4 || fence != 5 {
			return 999
		}
		*index = 33
		return -73
	})
	return *(*unsafe.Pointer)(unsafe.Pointer(&pc))
})

var bindWordProbe = sync.OnceValue(func() unsafe.Pointer {
	pc := native.NewCallback(func(cmd uintptr, point uint32, layout uintptr, first, count uint32, sets *DescriptorSet, n uint32, offsets *uint32) {
		stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
		runtime.GC()
		if cmd == 1 && point == 2 && layout == 1<<48+3 && first == 4 && count == 1 && *sets == 1<<55+6 && n == 1 && *offsets == 0x80000008 {
			*offsets = 99
		}
	})
	return *(*unsafe.Pointer)(unsafe.Pointer(&pc))
})

func TestTrogonWordCallsOutput(t *testing.T) {
	var c Commands
	var index uint32
	if c.AcquireNextImageKHR(0, 0, 0, 0, 0, &index) != ErrorInitializationFailed || index != 0 {
		t.Fatal("unloaded status procedure changed the output")
	}
	c.acquireNextImageKHR = acquireWordProbe()
	if status := c.AcquireNextImageKHR(17, 1<<55+2, ^uint64(0), 4, 5, &index); status != -73 || index != 33 {
		t.Fatalf("result %d, index %d", status, index)
	}
	c.cmdBindDescriptorSets = bindWordProbe()
	set, offset := DescriptorSet(1<<55+6), uint32(0x80000008)
	c.CmdBindDescriptorSets(1, 2, 1<<48+3, 4, 1, &set, 1, &offset)
	if offset != 99 {
		t.Fatal("eighth argument lost across callback")
	}
}

// Keep the callbacks alive across -count runs. The tests use one synchronous
// call at a time, including when a callback forces the Go stack to grow.
type commandArgs struct {
	executeCB, secondary, stencilCB, timestampCB, pool, blendCB uintptr
	count, mask, reference, stage, query                        uint32
	blend                                                       [4]float32
}

var received commandArgs

var commandProbes = sync.OnceValue(func() *Commands {
	entry := func(fn any) unsafe.Pointer {
		pc := native.NewCallback(fn)
		return *(*unsafe.Pointer)(unsafe.Pointer(&pc))
	}
	return &Commands{
		cmdExecuteCommands: entry(func(cb uintptr, count uint32, buffers *CommandBuffer) {
			stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
			runtime.GC()
			received.executeCB, received.count, received.secondary = cb, count, uintptr(*buffers)
		}),
		cmdSetStencilReference: entry(func(cb uintptr, mask, reference uint32) {
			received.stencilCB, received.mask, received.reference = cb, mask, reference
		}),
		cmdWriteTimestamp: entry(func(cb uintptr, stage uint32, pool uintptr, query uint32) {
			received.timestampCB, received.stage, received.pool, received.query = cb, stage, pool, query
		}),
		cmdSetBlendConstants: entry(func(cb uintptr, blend *[4]float32) {
			stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
			runtime.GC()
			received.blendCB, received.blend = cb, *blend
		}),
	}
})

func TestTrogonWordCallsCommandArgs(t *testing.T) {
	const cb = 1<<54 + 9
	want := commandArgs{
		executeCB: cb, count: 1, secondary: 1<<47 + 5,
		stencilCB: cb, mask: 3, reference: 0xffffffff,
		timestampCB: cb, stage: 0x400, pool: 1<<49 + 11, query: 0x80000002,
		blendCB: cb, blend: [4]float32{0.25, -1, 2, 0.5},
	}
	received = commandArgs{}
	c := commandProbes()
	secondary := CommandBuffer(want.secondary)
	c.CmdExecuteCommands(cb, want.count, &secondary)
	c.CmdSetStencilReference(cb, StencilFaceFlags(want.mask), want.reference)
	c.CmdWriteTimestamp(cb, PipelineStageFlagBits(want.stage), QueryPool(want.pool), want.query)
	NewCmdList(c).SetBlendConstants(cb, want.blend)
	if received != want {
		t.Fatalf("command arguments after callbacks and GC: got %+v, want %+v", received, want)
	}
}
