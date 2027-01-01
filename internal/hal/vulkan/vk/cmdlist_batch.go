//go:build !(js && wasm)

package vk

import (
	"runtime"
	"slices"
	"unsafe"

	"runtime/native"
)

// flushBatch makes the recorded calls of every chunk in order with one
// native.CallBatch: one transition into C for the whole held pass instead of
// one Trogon Native call per command. Each record becomes the C call its Commands
// wrapper would make, with pointer arguments pointing at the record's data
// words, which live in the list's heap chunks until the batch returns. A
// record whose function was not loaded is skipped, as the wrapper skips it.
func (l *CmdList) flushBatch() {
	b := l.prepareBatch()
	if len(b) > 0 {
		// CallBatch fails only on a platform that cannot call C at all,
		// where no Commands could have been loaded.
		_ = native.CallBatch(b)
	}
	runtime.KeepAlive(l.chunks)
	clear(b) // drop the function pointers until the next flush
}

// prepareBatch reserves space once for the whole pass. Write directly into
// the reusable slots, compacting out commands missing on this device.
func (l *CmdList) prepareBatch() []native.BatchCall {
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

// setBatchArgs writes directly into a reused call slot, including trailing
// zeros. Building an array literal here can force a temporary and a full copy.
func setBatchArgs(dst *native.BatchCall, cb, a, b, c, d, e, f uintptr) {
	dst.Args[0], dst.Args[1], dst.Args[2], dst.Args[3] = cb, a, b, c
	dst.Args[4], dst.Args[5], dst.Args[6], dst.Args[7] = d, e, f, 0
}

// fillCall writes the C call of record r into dst. All pointer arguments
// refer to the same chunk that owns the record.
func (l *CmdList) fillCall(dst *native.BatchCall, r *cmdRecord, data []uint64) bool {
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
		dst.Fn = c.cmdBindPipeline
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), 0, 0, 0, 0)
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
		dst.Fn = c.cmdBindVertexBuffers
		count := uint32(1)
		if pairVertexBindings {
			count = uint32(a[1])
		}
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(count), ptr(r.data), ptr(r.data+count), 0, 0)
	case opBindIndexBuffer:
		dst.Fn = c.cmdBindIndexBuffer
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), 0, 0, 0)
	case opSetViewport:
		dst.Fn = c.cmdSetViewport
		setBatchArgs(dst, cb, 0, 1, ptr(r.data), 0, 0, 0)
	case opSetScissor:
		dst.Fn = c.cmdSetScissor
		setBatchArgs(dst, cb, 0, 1, ptr(r.data), 0, 0, 0)
	case opSetBlendConstants:
		dst.Fn = c.cmdSetBlendConstants
		setBatchArgs(dst, cb, ptr(r.data), 0, 0, 0, 0, 0)
	case opSetStencilReference:
		dst.Fn = c.cmdSetStencilReference
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), 0, 0, 0, 0)
	case opSetFragmentShadingRate:
		dst.Fn = c.cmdSetFragmentShadingRateKHR
		setBatchArgs(dst, cb, ptr(r.data), ptr(r.data+1), 0, 0, 0, 0)
	case opBeginRenderPass:
		info := at[RenderPassBeginInfo](data, r.data)
		if info.ClearValueCount > 0 {
			info.PClearValues = at[ClearValue](data, r.data+uint32(wordsOf[RenderPassBeginInfo]()))
		}
		dst.Fn = c.cmdBeginRenderPass
		setBatchArgs(dst, cb, ptr(r.data), uintptr(a[0]), 0, 0, 0, 0)
	case opEndRenderPass:
		dst.Fn = c.cmdEndRenderPass
		setBatchArgs(dst, cb, 0, 0, 0, 0, 0, 0)
	case opDrawMeshTasks:
		dst.Fn = c.cmdDrawMeshTasksEXT
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), 0, 0, 0)
	case opDrawMeshTasksIndirect:
		dst.Fn = c.cmdDrawMeshTasksIndirectEXT
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), 0, 0)
	case opDrawIndirect:
		dst.Fn = c.cmdDrawIndirect
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), 0, 0)
	case opDrawIndexedIndirect:
		dst.Fn = c.cmdDrawIndexedIndirect
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), 0, 0)
	case opDrawIndirectCount:
		dst.Fn = c.cmdDrawIndirectCount
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), uintptr(a[4]), uintptr(a[5]))
	case opDrawIndexedIndirectCount:
		dst.Fn = c.cmdDrawIndexedIndirectCount
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), uintptr(a[4]), uintptr(a[5]))
	case opExecuteCommands:
		dst.Fn = c.cmdExecuteCommands
		setBatchArgs(dst, cb, 1, ptr(r.data), 0, 0, 0, 0)
	case opWriteTimestamp:
		dst.Fn = c.cmdWriteTimestamp
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), 0, 0, 0)
	case opDispatch:
		dst.Fn = c.cmdDispatch
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), 0, 0, 0)
	case opDispatchIndirect:
		dst.Fn = c.cmdDispatchIndirect
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), 0, 0, 0, 0)
	case opMemoryBarrier2:
		info := at[DependencyInfo](data, r.data)
		info.PMemoryBarriers = at[MemoryBarrier2](data, r.data+uint32(wordsOf[DependencyInfo]()))
		dst.Fn = c.cmdPipelineBarrier2
		setBatchArgs(dst, cb, ptr(r.data), 0, 0, 0, 0, 0)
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
		dst.Fn = c.cmdPipelineBarrier2
		setBatchArgs(dst, cb, ptr(r.data), 0, 0, 0, 0, 0)
	case opPushConstants:
		dst.Fn = c.cmdPushConstants
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), uintptr(a[3]), ptr(r.data), 0)
	case opBeginDebugLabel:
		dst.Fn = c.cmdBeginDebugUtilsLabelEXT
		setBatchArgs(dst, cb, fillLabelCall(r, data), 0, 0, 0, 0, 0)
	case opEndDebugLabel:
		dst.Fn = c.cmdEndDebugUtilsLabelEXT
		setBatchArgs(dst, cb, 0, 0, 0, 0, 0, 0)
	case opInsertDebugLabel:
		dst.Fn = c.cmdInsertDebugUtilsLabelEXT
		setBatchArgs(dst, cb, fillLabelCall(r, data), 0, 0, 0, 0, 0)
	case opBeginQuery:
		dst.Fn = c.cmdBeginQuery
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), uintptr(a[2]), 0, 0, 0)
	case opEndQuery:
		dst.Fn = c.cmdEndQuery
		setBatchArgs(dst, cb, uintptr(a[0]), uintptr(a[1]), 0, 0, 0, 0)
	default:
		panic("vk: CmdList record with unknown op")
	}
	return dst.Fn != nil
}
