//go:build !(js && wasm)

package vk

import (
	"runtime"
	"unsafe"

	"runtime/native"
)

// A CmdList holds the vkCmd* calls of a render pass back so that commands
// the encoder only learns it needs when the pass ends, its barriers, can
// still go into the command buffer ahead of the pass.
//
// While holding (SetHold), every method records its call: its arguments are
// copied into Go memory, including what a pointer argument points to, so
// nothing the caller passed needs to outlive the method. Flush then makes
// the recorded calls in order, individually on immediate builds. The
// command buffer receives the same commands in the same order as if they
// had been made at once. A vkCmd* function returns nothing and only appends
// to its command buffer, so the delay is invisible to Vulkan.
//
// While not holding, every method calls the driver at once, as the Commands
// wrapper does.
//
// Records and their argument words come in fixed heap chunks. A list grows
// by a chunk when one is full and keeps the chunks for later passes.
//
// A CmdList is not safe for concurrent use: one belongs to one command
// encoder, which records from one goroutine at a time.
type CmdList struct {
	cmds   *Commands
	chunks []*cmdChunk // filled in order; chunks[cur] is being filled
	cur    int
	hold   bool

	// batch is the C calls of a flush, kept between flushes (cmdlist_batch.go).
	batch []native.BatchCall

	// replay, when set, receives each record instead of the driver (tests).
	replay func(r *cmdRecord, data []uint64)

	// direct holds what the pointer arguments of a call made at once point
	// to. A method that passed the address of its own parameter would have
	// that parameter moved to the heap on every call, holding or not, since
	// Go memory a C call reads must not move (ffi_call.go); the list is heap
	// memory already.
	direct directArgs
}

// directArgs are the pointees of the calls a CmdList makes at once.
type directArgs struct {
	set         DescriptorSet
	offsets     []uint32
	buffer      Buffer
	offset      DeviceSize
	viewport    Viewport
	scissor     Rect2D
	blend       [4]float32
	secondary   CommandBuffer
	begin       RenderPassBeginInfo
	clears      []ClearValue
	barrier     MemoryBarrier2
	barrierInfo DependencyInfo
	pushData    []byte
	label       DebugUtilsLabelEXT
	labelName   []byte
	rate        shadingRate
}

// cmdChunk is one fixed block of records and the argument words they copy.
type cmdChunk struct {
	recs [cmdChunkRecords]cmdRecord
	data [cmdChunkWords]uint64
	n    int
	used int
}

const (
	cmdChunkRecords = 512
	cmdChunkWords   = 2048
)

// cmdOp names the vkCmd* function a record calls.
type cmdOp uint8

const (
	opDraw cmdOp = iota + 1
	opDrawIndexed
	opBindPipeline
	opBindDescriptorSet
	opBindVertexBuffer
	opBindIndexBuffer
	opSetViewport
	opSetScissor
	opSetBlendConstants
	opSetStencilReference
	opBeginRenderPass
	opEndRenderPass
	opDrawIndirect
	opDrawIndexedIndirect
	opDrawIndirectCount
	opDrawIndexedIndirectCount
	opExecuteCommands
	opWriteTimestamp
	opDispatch
	opDispatchIndirect
	opMemoryBarrier2
	opPipelineBarrier2
	opPushConstants
	opBeginDebugLabel
	opEndDebugLabel
	opInsertDebugLabel
	opBeginQuery
	opEndQuery
	opSetFragmentShadingRate
	opDrawMeshTasks
	opDrawMeshTasksIndirect
)

// cmdRecord is one recorded call: the command buffer, up to seven scalar
// arguments, and where in the chunk's data words the call's pointees start.
type cmdRecord struct {
	op   cmdOp
	data uint32 // index of the first data word of this record
	cb   CommandBuffer
	args [7]uint64
}

// NewCmdList returns an empty list that calls through cmds.
func NewCmdList(cmds *Commands) *CmdList {
	return &CmdList{cmds: cmds, chunks: []*cmdChunk{new(cmdChunk)}}
}

// Pending reports whether the list holds calls not yet made.
func (l *CmdList) Pending() bool { return l.chunks[0].n > 0 }

// Chunks is the number of chunks holding recorded calls. A caller that may
// flush in the middle of what it records (a compute pass) flushes when this
// grows, so a long pass keeps a few chunks instead of one per 512 calls.
func (l *CmdList) Chunks() int {
	if !l.Pending() {
		return 0
	}
	return l.cur + 1
}

// Holding reports whether the list records calls instead of making them.
func (l *CmdList) Holding() bool { return l.hold }

// SetHold makes the list record the calls of its methods (hold true) or make
// them at once (hold false). It does not flush: calls recorded while holding
// stay until Flush.
func (l *CmdList) SetHold(hold bool) { l.hold = hold }

// Bind makes the list call through cmds, the commands of the device its
// encoder now belongs to. The list must be empty.
func (l *CmdList) Bind(cmds *Commands) {
	if l.cmds == cmds {
		return
	}
	if l.Pending() {
		panic("vk: CmdList rebound with calls pending")
	}
	l.cmds = cmds
}

// Discard drops the recorded calls without making them, for a command buffer
// that is being discarded.
func (l *CmdList) Discard() {
	for _, c := range l.chunks[:l.cur+1] {
		c.n, c.used = 0, 0
	}
	l.cur = 0
}

// Flush issues recorded calls in order. Immediate builds keep a separate
// runtime transition per command even when query resets require deferral.
func (l *CmdList) Flush() {
	if l.replay == nil {
		l.flushRecorded()
	}
	for _, c := range l.chunks[:l.cur+1] {
		if l.replay != nil {
			for i := range c.recs[:c.n] {
				l.replay(&c.recs[i], c.data[:])
			}
		}
		c.n, c.used = 0, 0
	}
	l.cur = 0
}

// record returns the next record for op, with words zeroed data words for
// its pointees. When the chunk is full it moves on to the next one.
func (l *CmdList) record(op cmdOp, cb CommandBuffer, words int) (*cmdRecord, []uint64) {
	c := l.chunks[l.cur]
	if c.n == cmdChunkRecords || c.used+words > cmdChunkWords {
		l.cur++
		if l.cur == len(l.chunks) {
			l.chunks = append(l.chunks, new(cmdChunk))
		}
		c = l.chunks[l.cur]
	}
	r := &c.recs[c.n]
	c.n++
	*r = cmdRecord{op: op, data: uint32(c.used), cb: cb}
	data := c.data[c.used : c.used+words : c.used+words]
	clear(data)
	c.used += words
	return r, data
}

// scalarRecord reserves a record without touching the data arena. The
// caller overwrites the complete argument array.
func (l *CmdList) scalarRecord(op cmdOp, cb CommandBuffer) *cmdRecord {
	c := l.chunks[l.cur]
	if c.n == cmdChunkRecords {
		r, _ := l.record(op, cb, 0)
		return r
	}
	r := &c.recs[c.n]
	c.n++
	r.op, r.cb, r.data = op, cb, uint32(c.used)
	return r
}

// wordsOf is the number of data words a T takes.
func wordsOf[T any]() int {
	var v T
	return int(unsafe.Sizeof(v)+7) / 8
}

// at returns the data word i as a *T.
func at[T any](data []uint64, i uint32) *T {
	return (*T)(unsafe.Pointer(&data[i]))
}

// Draw calls or records vkCmdDraw.
func (l *CmdList) Draw(cb CommandBuffer, vertexCount, instanceCount, firstVertex, firstInstance uint32) {
	if !l.hold {
		if !l.cmds.tryNativeDraw(cb, vertexCount, instanceCount, firstVertex, firstInstance) {
			l.cmds.CmdDraw(cb, vertexCount, instanceCount, firstVertex, firstInstance)
		}
		return
	}
	r := l.scalarRecord(opDraw, cb)
	r.args = [7]uint64{uint64(vertexCount), uint64(instanceCount), uint64(firstVertex), uint64(firstInstance)}
}

// DrawIndexed calls or records vkCmdDrawIndexed.
func (l *CmdList) DrawIndexed(cb CommandBuffer, indexCount, instanceCount, firstIndex uint32, vertexOffset int32, firstInstance uint32) {
	if !l.hold {
		if !l.cmds.tryNativeDrawIndexed(cb, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance) {
			l.cmds.CmdDrawIndexed(cb, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance)
		}
		return
	}
	r := l.scalarRecord(opDrawIndexed, cb)
	r.args[0], r.args[1] = uint64(indexCount), uint64(instanceCount)
	r.args[2], r.args[3], r.args[4] = uint64(firstIndex), uint64(uint32(vertexOffset)), uint64(firstInstance)
	clear(r.args[5:])
}

// BindPipeline calls or records vkCmdBindPipeline.
func (l *CmdList) BindPipeline(cb CommandBuffer, bindPoint PipelineBindPoint, pipeline Pipeline) {
	if !l.hold {
		l.cmds.CmdBindPipeline(cb, bindPoint, pipeline)
		return
	}
	r := l.scalarRecord(opBindPipeline, cb)
	r.args = [7]uint64{uint64(uint32(bindPoint)), uint64(pipeline)}
}

// BindDescriptorSet calls or records vkCmdBindDescriptorSets for one set.
func (l *CmdList) BindDescriptorSet(cb CommandBuffer, bindPoint PipelineBindPoint, layout PipelineLayout, index uint32, set DescriptorSet, dynamicOffsets []uint32) {
	if !l.hold {
		d := &l.direct
		d.set = set
		var pOffsets *uint32
		if len(dynamicOffsets) > 0 {
			d.offsets = append(d.offsets[:0], dynamicOffsets...)
			pOffsets = &d.offsets[0]
		}
		l.cmds.CmdBindDescriptorSets(cb, bindPoint, layout, index, 1, &d.set, uint32(len(dynamicOffsets)), pOffsets)
		return
	}
	// The common binding has no dynamic offsets. Both the record and
	// its only data word are written in full, even when the chunk is reused.
	if len(dynamicOffsets) == 0 {
		c := l.chunks[l.cur]
		if c.n < cmdChunkRecords && c.used < cmdChunkWords {
			c.data[c.used] = uint64(set)
			r := &c.recs[c.n]
			r.op, r.cb, r.data = opBindDescriptorSet, cb, uint32(c.used)
			r.args[0], r.args[1], r.args[2] = uint64(uint32(bindPoint)), uint64(layout), uint64(index)
			clear(r.args[3:])
			c.n++
			c.used++
			return
		}
	}
	r, data := l.record(opBindDescriptorSet, cb, 1+(len(dynamicOffsets)+1)/2)
	data[0] = uint64(set)
	if len(dynamicOffsets) > 0 {
		copy(unsafe.Slice((*uint32)(unsafe.Pointer(&data[1])), len(dynamicOffsets)), dynamicOffsets)
	}
	r.args = [7]uint64{uint64(uint32(bindPoint)), uint64(layout), uint64(index), uint64(len(dynamicOffsets))}
}

// BindVertexBuffer calls or records vkCmdBindVertexBuffers. With the
// trogon_vertex_pairs tag, adjacent bindings share a recorded call
// when the second slot immediately follows the first. Never look past a
// command, a chunk boundary or the end of the available data arena.
func (l *CmdList) BindVertexBuffer(cb CommandBuffer, binding uint32, buffer Buffer, offset DeviceSize) {
	if !l.hold {
		d := &l.direct
		d.buffer, d.offset = buffer, offset
		l.cmds.CmdBindVertexBuffers(cb, binding, 1, &d.buffer, &d.offset)
		return
	}
	if pairVertexBindings {
		c := l.chunks[l.cur]
		if c.n > 0 && c.used+2 <= len(c.data) {
			prev := &c.recs[c.n-1]
			if prev.op == opBindVertexBuffer && prev.cb == cb && prev.args[1] == 1 && prev.args[0]+1 == uint64(binding) {
				// Vulkan expects separate contiguous arrays of handles and
				// byte offsets. Slide the first offset behind the new handle.
				i := c.used
				c.data[i-1], c.data[i], c.data[i+1] = uint64(buffer), c.data[i-1], uint64(offset)
				c.used += 2
				prev.args[1] = 2
				return
			}
		}
	}
	r, data := l.record(opBindVertexBuffer, cb, 2)
	data[0], data[1] = uint64(buffer), uint64(offset)
	r.args = [7]uint64{uint64(binding)}
	if pairVertexBindings {
		r.args[1] = 1
	}
}

// BindIndexBuffer calls or records vkCmdBindIndexBuffer.
func (l *CmdList) BindIndexBuffer(cb CommandBuffer, buffer Buffer, offset DeviceSize, indexType IndexType) {
	if !l.hold {
		l.cmds.CmdBindIndexBuffer(cb, buffer, offset, indexType)
		return
	}
	r := l.scalarRecord(opBindIndexBuffer, cb)
	r.args = [7]uint64{uint64(buffer), uint64(offset), uint64(uint32(indexType))}
}

// SetViewport calls or records vkCmdSetViewport for viewport 0.
func (l *CmdList) SetViewport(cb CommandBuffer, viewport Viewport) {
	if !l.hold {
		l.direct.viewport = viewport
		l.cmds.CmdSetViewport(cb, 0, 1, &l.direct.viewport)
		return
	}
	_, data := l.record(opSetViewport, cb, wordsOf[Viewport]())
	*at[Viewport](data, 0) = viewport
}

// SetScissor calls or records vkCmdSetScissor for scissor 0.
func (l *CmdList) SetScissor(cb CommandBuffer, scissor Rect2D) {
	if !l.hold {
		l.direct.scissor = scissor
		l.cmds.CmdSetScissor(cb, 0, 1, &l.direct.scissor)
		return
	}
	_, data := l.record(opSetScissor, cb, wordsOf[Rect2D]())
	*at[Rect2D](data, 0) = scissor
}

// SetBlendConstants calls or records vkCmdSetBlendConstants.
func (l *CmdList) SetBlendConstants(cb CommandBuffer, constants [4]float32) {
	if !l.hold {
		// Commands.CmdSetBlendConstants takes the array by value and
		// passes its address, which allocates it: call through the list's
		// copy instead.
		if l.cmds.cmdSetBlendConstants == nil {
			return
		}
		l.direct.blend = constants
		p := unsafe.Pointer(&l.direct.blend)
		if useWordCalls {
			call := registerCall{Entry: l.cmds.cmdSetBlendConstants, Args: [6]uintptr{uintptr(cb), uintptr(p)}}
			_, _ = call.Invoke()
			if ffiAlwaysFalse {
				ffiEscape(p)
			}
			runtime.KeepAlive(l)
			return
		}
		args := [2]unsafe.Pointer{unsafe.Pointer(&cb), unsafe.Pointer(&p)}
		_ = ffiCall(&SigVoidHandlePtr, l.cmds.cmdSetBlendConstants, nil, args[:])
		return
	}
	_, data := l.record(opSetBlendConstants, cb, wordsOf[[4]float32]())
	*at[[4]float32](data, 0) = constants
}

// SetStencilReference calls or records vkCmdSetStencilReference.
func (l *CmdList) SetStencilReference(cb CommandBuffer, faceMask StencilFaceFlags, reference uint32) {
	if !l.hold {
		l.cmds.CmdSetStencilReference(cb, faceMask, reference)
		return
	}
	r := l.scalarRecord(opSetStencilReference, cb)
	r.args = [7]uint64{uint64(uint32(faceMask)), uint64(reference)}
}

// BeginRenderPass calls or records vkCmdBeginRenderPass. Either way the list
// copies info and its clear values, so info.PNext must be nil and nothing
// info points to needs to outlive the call.
func (l *CmdList) BeginRenderPass(cb CommandBuffer, info *RenderPassBeginInfo, contents SubpassContents) {
	if info.PNext != nil {
		panic("vk: CmdList cannot copy a render pass begin info with a pNext chain")
	}
	n := int(info.ClearValueCount)
	if !l.hold {
		d := &l.direct
		d.begin = beginInfoScalars(info)
		if n > 0 {
			d.clears = append(d.clears[:0], unsafe.Slice(info.PClearValues, n)...)
			d.begin.PClearValues = &d.clears[0]
		}
		l.cmds.CmdBeginRenderPass(cb, &d.begin, contents)
		return
	}
	infoWords, clearWords := wordsOf[RenderPassBeginInfo](), wordsOf[ClearValue]()
	r, data := l.record(opBeginRenderPass, cb, infoWords+n*clearWords)
	*at[RenderPassBeginInfo](data, 0) = beginInfoScalars(info) // PClearValues set when replayed
	if n > 0 {
		copy(unsafe.Slice(at[ClearValue](data, uint32(infoWords)), n), unsafe.Slice(info.PClearValues, n))
	}
	r.args = [7]uint64{uint64(uint32(contents))}
}

// beginInfoScalars returns info without its pointers. Copied field by field,
// so that info's pointees do not escape: a copy of the whole struct stored in
// the list would move the caller's clear values to the heap.
func beginInfoScalars(info *RenderPassBeginInfo) RenderPassBeginInfo {
	return RenderPassBeginInfo{
		SType:           info.SType,
		RenderPass:      info.RenderPass,
		Framebuffer:     info.Framebuffer,
		RenderArea:      info.RenderArea,
		ClearValueCount: info.ClearValueCount,
	}
}

// EndRenderPass calls or records vkCmdEndRenderPass.
func (l *CmdList) EndRenderPass(cb CommandBuffer) {
	if !l.hold {
		l.cmds.CmdEndRenderPass(cb)
		return
	}
	l.record(opEndRenderPass, cb, 0)
}

// DrawIndirect calls or records vkCmdDrawIndirect.
func (l *CmdList) DrawIndirect(cb CommandBuffer, buffer Buffer, offset DeviceSize, drawCount, stride uint32) {
	if !l.hold {
		l.cmds.CmdDrawIndirect(cb, buffer, offset, drawCount, stride)
		return
	}
	r := l.scalarRecord(opDrawIndirect, cb)
	r.args = [7]uint64{uint64(buffer), uint64(offset), uint64(drawCount), uint64(stride)}
}

// DrawIndexedIndirect calls or records vkCmdDrawIndexedIndirect.
func (l *CmdList) DrawIndexedIndirect(cb CommandBuffer, buffer Buffer, offset DeviceSize, drawCount, stride uint32) {
	if !l.hold {
		l.cmds.CmdDrawIndexedIndirect(cb, buffer, offset, drawCount, stride)
		return
	}
	r := l.scalarRecord(opDrawIndexedIndirect, cb)
	r.args = [7]uint64{uint64(buffer), uint64(offset), uint64(drawCount), uint64(stride)}
}

// DrawIndirectCount calls or records vkCmdDrawIndirectCount.
func (l *CmdList) DrawIndirectCount(cb CommandBuffer, buffer Buffer, offset DeviceSize,
	countBuffer Buffer, countBufferOffset DeviceSize, maxDrawCount, stride uint32) {
	if !l.hold {
		l.cmds.CmdDrawIndirectCount(cb, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride)
		return
	}
	r := l.scalarRecord(opDrawIndirectCount, cb)
	r.args = [7]uint64{uint64(buffer), uint64(offset), uint64(countBuffer), uint64(countBufferOffset), uint64(maxDrawCount), uint64(stride)}
}

// DrawIndexedIndirectCount calls or records vkCmdDrawIndexedIndirectCount.
func (l *CmdList) DrawIndexedIndirectCount(cb CommandBuffer, buffer Buffer, offset DeviceSize,
	countBuffer Buffer, countBufferOffset DeviceSize, maxDrawCount, stride uint32) {
	if !l.hold {
		l.cmds.CmdDrawIndexedIndirectCount(cb, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride)
		return
	}
	r := l.scalarRecord(opDrawIndexedIndirectCount, cb)
	r.args = [7]uint64{uint64(buffer), uint64(offset), uint64(countBuffer), uint64(countBufferOffset), uint64(maxDrawCount), uint64(stride)}
}

// ExecuteCommands calls or records vkCmdExecuteCommands for one secondary
// command buffer.
func (l *CmdList) ExecuteCommands(cb CommandBuffer, secondary CommandBuffer) {
	if !l.hold {
		l.direct.secondary = secondary
		l.cmds.CmdExecuteCommands(cb, 1, &l.direct.secondary)
		return
	}
	_, data := l.record(opExecuteCommands, cb, 1)
	data[0] = uint64(secondary)
}

// WriteTimestamp calls or records vkCmdWriteTimestamp.
func (l *CmdList) WriteTimestamp(cb CommandBuffer, stage PipelineStageFlagBits, pool QueryPool, query uint32) {
	if !l.hold {
		l.cmds.CmdWriteTimestamp(cb, stage, pool, query)
		return
	}
	r := l.scalarRecord(opWriteTimestamp, cb)
	r.args = [7]uint64{uint64(uint32(stage)), uint64(pool), uint64(query)}
}

// Dispatch calls or records vkCmdDispatch.
func (l *CmdList) Dispatch(cb CommandBuffer, x, y, z uint32) {
	if !l.hold {
		l.cmds.CmdDispatch(cb, x, y, z)
		return
	}
	r := l.scalarRecord(opDispatch, cb)
	r.args = [7]uint64{uint64(x), uint64(y), uint64(z)}
}

// DispatchIndirect calls or records vkCmdDispatchIndirect.
func (l *CmdList) DispatchIndirect(cb CommandBuffer, buffer Buffer, offset DeviceSize) {
	if !l.hold {
		l.cmds.CmdDispatchIndirect(cb, buffer, offset)
		return
	}
	r := l.scalarRecord(opDispatchIndirect, cb)
	r.args = [7]uint64{uint64(buffer), uint64(offset)}
}

// MemoryBarrier2 calls or records vkCmdPipelineBarrier2 with the one global
// memory barrier b. vkCmdPipelineBarrier takes ten arguments, more than a
// batched call carries; its synchronization2 form takes two. The device
// must have enabled synchronization2 (HasPipelineBarrier2).
func (l *CmdList) MemoryBarrier2(cb CommandBuffer, b MemoryBarrier2) {
	b.SType = StructureTypeMemoryBarrier2
	if !l.hold {
		d := &l.direct
		d.barrier = b
		d.barrierInfo = DependencyInfo{SType: StructureTypeDependencyInfo, MemoryBarrierCount: 1, PMemoryBarriers: &d.barrier}
		l.cmds.CmdPipelineBarrier2(cb, &d.barrierInfo)
		return
	}
	infoWords := wordsOf[DependencyInfo]()
	_, data := l.record(opMemoryBarrier2, cb, infoWords+wordsOf[MemoryBarrier2]())
	*at[DependencyInfo](data, 0) = DependencyInfo{SType: StructureTypeDependencyInfo, MemoryBarrierCount: 1}
	*at[MemoryBarrier2](data, uint32(infoWords)) = b
}

// ExtendMemoryBarrier2 widens the last held global dependency in place.
// The added scopes apply to all memory. Never cross another command, a
// command buffer boundary, or an extension-specific barrier.
func (l *CmdList) ExtendMemoryBarrier2(cb CommandBuffer, stages PipelineStageFlags2, access AccessFlags2) bool {
	if !l.hold {
		return false
	}
	c := l.chunks[l.cur]
	if c.n == 0 {
		return false
	}
	last := &c.recs[c.n-1]
	if last.op != opMemoryBarrier2 || last.cb != cb {
		return false
	}
	b := at[MemoryBarrier2](c.data[:], last.data+uint32(wordsOf[DependencyInfo]()))
	if b.PNext != nil {
		return false
	}
	b.SrcStageMask |= stages
	b.DstStageMask |= stages
	b.SrcAccessMask |= access
	b.DstAccessMask |= access
	return true
}

// barriersPerRecord bounds the buffer and the image barriers of one recorded
// vkCmdPipelineBarrier2, so that a record's data words fit in a chunk
// (cmdChunkWords). PipelineBarrier2 splits longer lists over several
// records: consecutive barriers with the same stages order the same
// commands as one barrier holding all of them.
const barriersPerRecord = 64

// PipelineBarrier2 calls or records vkCmdPipelineBarrier2 with buffer and
// image memory barriers, each carrying its own stages. Recording copies
// them. The device must have enabled synchronization2 (HasPipelineBarrier2).
func (l *CmdList) PipelineBarrier2(cb CommandBuffer, buffers []BufferMemoryBarrier2, images []ImageMemoryBarrier2) {
	if len(buffers) == 0 && len(images) == 0 {
		return
	}
	if !l.hold {
		info := DependencyInfo{
			SType:                    StructureTypeDependencyInfo,
			BufferMemoryBarrierCount: uint32(len(buffers)),
			ImageMemoryBarrierCount:  uint32(len(images)),
		}
		if len(buffers) > 0 {
			info.PBufferMemoryBarriers = &buffers[0]
		}
		if len(images) > 0 {
			info.PImageMemoryBarriers = &images[0]
		}
		l.cmds.CmdPipelineBarrier2(cb, &info)
		return
	}
	infoWords, bufWords, imgWords := wordsOf[DependencyInfo](), wordsOf[BufferMemoryBarrier2](), wordsOf[ImageMemoryBarrier2]()
	for len(buffers) > 0 || len(images) > 0 {
		nb, ni := min(len(buffers), barriersPerRecord), min(len(images), barriersPerRecord)
		_, data := l.record(opPipelineBarrier2, cb, infoWords+nb*bufWords+ni*imgWords)
		*at[DependencyInfo](data, 0) = DependencyInfo{
			SType:                    StructureTypeDependencyInfo,
			BufferMemoryBarrierCount: uint32(nb),
			ImageMemoryBarrierCount:  uint32(ni),
		}
		if nb > 0 {
			copy(unsafe.Slice(at[BufferMemoryBarrier2](data, uint32(infoWords)), nb), buffers[:nb])
		}
		if ni > 0 {
			copy(unsafe.Slice(at[ImageMemoryBarrier2](data, uint32(infoWords+nb*bufWords)), ni), images[:ni])
		}
		buffers, images = buffers[nb:], images[ni:]
	}
}
