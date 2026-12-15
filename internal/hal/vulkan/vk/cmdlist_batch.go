//go:build !(js && wasm)

package vk

import (
	"runtime"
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
	b := l.batch[:0]
	for _, c := range l.chunks[:l.cur+1] {
		for i := range c.recs[:c.n] {
			if call, ok := l.batchCall(&c.recs[i], c.data[:]); ok {
				b = append(b, call)
			}
		}
	}
	l.batch = b
	if len(b) > 0 {
		// CallBatch fails only on a platform that cannot call C at all,
		// where no Commands could have been loaded.
		_ = ffi.CallBatch(b)
	}
	runtime.KeepAlive(l.chunks)
	clear(b) // drop the function pointers until the next flush
}

// batchCall returns the C call of record r: the function and its arguments,
// in the order and width the vkCmd* prototype takes them. data is the
// chunk's data words.
func (l *CmdList) batchCall(r *cmdRecord, data []uint64) (ffi.BatchCall, bool) {
	c, a := l.cmds, &r.args
	ptr := func(i uint32) uintptr { return uintptr(unsafe.Pointer(&data[i])) }
	cb := uintptr(r.cb)
	var fn unsafe.Pointer
	var args [8]uintptr
	switch r.op {
	case opDraw:
		fn, args = c.cmdDraw, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3])}
	case opDrawIndexed:
		fn, args = c.cmdDrawIndexed, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), uintptr(a[4])}
	case opBindPipeline:
		fn, args = c.cmdBindPipeline, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1])}
	case opBindDescriptorSet:
		var offsets uintptr
		if a[3] > 0 {
			offsets = ptr(r.data + 1)
		}
		fn, args = c.cmdBindDescriptorSets, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), 1, ptr(r.data), uintptr(a[3]), offsets}
	case opBindVertexBuffer:
		fn, args = c.cmdBindVertexBuffers, [8]uintptr{cb, uintptr(a[0]), 1, ptr(r.data), ptr(r.data + 1)}
	case opBindIndexBuffer:
		fn, args = c.cmdBindIndexBuffer, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2])}
	case opSetViewport:
		fn, args = c.cmdSetViewport, [8]uintptr{cb, 0, 1, ptr(r.data)}
	case opSetScissor:
		fn, args = c.cmdSetScissor, [8]uintptr{cb, 0, 1, ptr(r.data)}
	case opSetBlendConstants:
		fn, args = c.cmdSetBlendConstants, [8]uintptr{cb, ptr(r.data)}
	case opSetStencilReference:
		fn, args = c.cmdSetStencilReference, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1])}
	case opBeginRenderPass:
		info := at[RenderPassBeginInfo](data, r.data)
		if info.ClearValueCount > 0 {
			info.PClearValues = at[ClearValue](data, r.data+uint32(wordsOf[RenderPassBeginInfo]()))
		}
		fn, args = c.cmdBeginRenderPass, [8]uintptr{cb, ptr(r.data), uintptr(a[0])}
	case opEndRenderPass:
		fn, args = c.cmdEndRenderPass, [8]uintptr{cb}
	case opDrawIndirect:
		fn, args = c.cmdDrawIndirect, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3])}
	case opDrawIndexedIndirect:
		fn, args = c.cmdDrawIndexedIndirect, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3])}
	case opDrawIndirectCount:
		fn, args = c.cmdDrawIndirectCount, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), uintptr(a[4]), uintptr(a[5])}
	case opDrawIndexedIndirectCount:
		fn, args = c.cmdDrawIndexedIndirectCount, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), uintptr(a[4]), uintptr(a[5])}
	case opExecuteCommands:
		fn, args = c.cmdExecuteCommands, [8]uintptr{cb, 1, ptr(r.data)}
	case opWriteTimestamp:
		fn, args = c.cmdWriteTimestamp, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2])}
	case opDispatch:
		fn, args = c.cmdDispatch, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2])}
	case opDispatchIndirect:
		fn, args = c.cmdDispatchIndirect, [8]uintptr{cb, uintptr(a[0]), uintptr(a[1])}
	case opMemoryBarrier2:
		info := at[DependencyInfo](data, r.data)
		info.PMemoryBarriers = at[MemoryBarrier2](data, r.data+uint32(wordsOf[DependencyInfo]()))
		fn, args = c.cmdPipelineBarrier2, [8]uintptr{cb, ptr(r.data)}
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
		fn, args = c.cmdPipelineBarrier2, [8]uintptr{cb, ptr(r.data)}
	default:
		panic("vk: CmdList record with unknown op")
	}
	return ffi.BatchCall{Fn: fn, Args: args}, fn != nil
}
