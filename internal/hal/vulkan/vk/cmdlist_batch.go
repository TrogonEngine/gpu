//go:build !(js && wasm)

package vk

import (
	"runtime"
	"slices"
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
)

// flushBatch makes the recorded calls of every chunk in order with one
// ffi.CallBatch: one transition into C for the whole held pass instead of
// one goffi call per command. Each record becomes the C call its Commands
// wrapper would make, with pointer arguments pointing at the record's data
// words, which live in the list's heap chunks until the batch returns. A
// record whose function was not loaded is skipped, as the wrapper skips it.
func (l *CmdList) flushBatch() {
	b := l.prepareBatch()
	if len(b) > 0 {
		// CallBatch fails only on a platform that cannot call C at all,
		// where no Commands could have been loaded.
		_ = ffi.CallBatch(b)
	}
	runtime.KeepAlive(l.chunks)
	clear(b) // drop the function pointers until the next flush
}

// prepareBatch reserves space once for the whole pass. Write directly into
// the reusable slots, compacting out commands missing on this device.
func (l *CmdList) prepareBatch() []ffi.BatchCall {
	chunks := l.chunks[:l.cur+1]
	total := 0
	for _, c := range chunks {
		total += c.n
	}
	b := slices.Grow(l.batch[:0], total)[:total]
	n := 0
	for _, c := range chunks {
		for i := range c.recs[:c.n] {
			if l.fillCall(&b[n], &c.recs[i], c.data[:]) {
				n++
			}
		}
	}
	l.batch = b[:n]
	return l.batch
}

// fillCall writes the C call of record r into dst. All pointer arguments
// refer to the same chunk that owns the record.
func (l *CmdList) fillCall(dst *ffi.BatchCall, r *cmdRecord, data []uint64) bool {
	c, a := l.cmds, &r.args
	ptr := func(i uint32) uintptr { return uintptr(unsafe.Pointer(&data[i])) }
	cb := uintptr(r.cb)
	dst.FixedArgs = 0
	switch r.op {
	case opDraw:
		dst.Fn = c.cmdDraw
		dst.Args[0], dst.Args[1], dst.Args[2] = cb, uintptr(a[0]), uintptr(a[1])
		dst.Args[3], dst.Args[4] = uintptr(a[2]), uintptr(a[3])
		clear(dst.Args[5:])
	case opDrawIndexed:
		dst.Fn = c.cmdDrawIndexed
		dst.Args[0], dst.Args[1], dst.Args[2] = cb, uintptr(a[0]), uintptr(a[1])
		dst.Args[3], dst.Args[4], dst.Args[5] = uintptr(a[2]), uintptr(a[3]), uintptr(a[4])
		clear(dst.Args[6:])
	case opBindPipeline:
		dst.Fn, dst.Args = c.cmdBindPipeline, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1])}
	case opBindDescriptorSet:
		var offsets uintptr
		if a[3] > 0 {
			offsets = ptr(r.data + 1)
		}
		dst.Fn = c.cmdBindDescriptorSets
		dst.Args[0], dst.Args[1], dst.Args[2] = cb, uintptr(a[0]), uintptr(a[1])
		dst.Args[3], dst.Args[4], dst.Args[5] = uintptr(a[2]), 1, ptr(r.data)
		dst.Args[6], dst.Args[7] = uintptr(a[3]), offsets
	case opBindVertexBuffer:
		dst.Fn, dst.Args = c.cmdBindVertexBuffers, [8]uintptr{cb, uintptr(a[0]), 1, ptr(r.data), ptr(r.data + 1)}
	case opBindIndexBuffer:
		dst.Fn, dst.Args = c.cmdBindIndexBuffer, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2])}
	case opSetViewport:
		dst.Fn, dst.Args = c.cmdSetViewport, [8]uintptr{cb, 0, 1, ptr(r.data)}
	case opSetScissor:
		dst.Fn, dst.Args = c.cmdSetScissor, [8]uintptr{cb, 0, 1, ptr(r.data)}
	case opSetBlendConstants:
		dst.Fn, dst.Args = c.cmdSetBlendConstants, [8]uintptr{cb, ptr(r.data)}
	case opSetStencilReference:
		dst.Fn, dst.Args = c.cmdSetStencilReference, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1])}
	case opBeginRenderPass:
		info := at[RenderPassBeginInfo](data, r.data)
		if info.ClearValueCount > 0 {
			info.PClearValues = at[ClearValue](data, r.data+uint32(wordsOf[RenderPassBeginInfo]()))
		}
		dst.Fn, dst.Args = c.cmdBeginRenderPass, [8]uintptr{cb, ptr(r.data), uintptr(a[0])}
	case opEndRenderPass:
		dst.Fn, dst.Args = c.cmdEndRenderPass, [8]uintptr{cb}
	case opDrawIndirect:
		dst.Fn, dst.Args = c.cmdDrawIndirect, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3])}
	case opDrawIndexedIndirect:
		dst.Fn, dst.Args = c.cmdDrawIndexedIndirect, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3])}
	case opDrawIndirectCount:
		dst.Fn, dst.Args = c.cmdDrawIndirectCount, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), uintptr(a[4]), uintptr(a[5])}
	case opDrawIndexedIndirectCount:
		dst.Fn, dst.Args = c.cmdDrawIndexedIndirectCount, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), uintptr(a[4]), uintptr(a[5])}
	case opExecuteCommands:
		dst.Fn, dst.Args = c.cmdExecuteCommands, [8]uintptr{cb, 1, ptr(r.data)}
	case opWriteTimestamp:
		dst.Fn, dst.Args = c.cmdWriteTimestamp, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2])}
	case opDispatch:
		dst.Fn, dst.Args = c.cmdDispatch, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2])}
	case opDispatchIndirect:
		dst.Fn, dst.Args = c.cmdDispatchIndirect, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1])}
	case opMemoryBarrier2:
		info := at[DependencyInfo](data, r.data)
		info.PMemoryBarriers = at[MemoryBarrier2](data, r.data+uint32(wordsOf[DependencyInfo]()))
		dst.Fn, dst.Args = c.cmdPipelineBarrier2, [8]uintptr{cb, ptr(r.data)}
	case opPipelineBarrier2:
		info := at[DependencyInfo](data, r.data)
		next := r.data + uint32(wordsOf[DependencyInfo]())
		if info.BufferMemoryBarrierCount > 0 {
			info.PBufferMemoryBarriers = at[BufferMemoryBarrier2](data, next)
		}
		next += info.BufferMemoryBarrierCount * uint32(wordsOf[BufferMemoryBarrier2]())
		if info.ImageMemoryBarrierCount > 0 {
			info.PImageMemoryBarriers = at[ImageMemoryBarrier2](data, next)
		}
		dst.Fn, dst.Args = c.cmdPipelineBarrier2, [8]uintptr{cb, ptr(r.data)}
	default:
		panic("vk: CmdList record with unknown op")
	}
	return dst.Fn != nil
}
