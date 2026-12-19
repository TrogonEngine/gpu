//go:build !(js && wasm)

package vk

import (
	"testing"
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
)

func (l *CmdList) batchCall(r *cmdRecord, data []uint64) (ffi.BatchCall, bool) {
	// Simulate a slot left behind by a longer command. Every call must
	// overwrite its arguments and clear the rest before reaching the driver.
	var call ffi.BatchCall
	for i := range call.Args {
		call.Args[i] = ^uintptr(0)
	}
	ok := l.fillCall(&call, r, data)
	return call, ok
}

// Each held command becomes the C call its Commands wrapper makes: the
// right function, and the arguments in prototype order, pointer arguments
// pointing at the record's copies.
func TestCmdListBatchCalls(t *testing.T) {
	var fns [18]byte // distinct addresses standing in for the driver's functions
	f := func(i int) unsafe.Pointer { return unsafe.Pointer(&fns[i]) }
	cmds := &Commands{
		cmdDraw: f(0), cmdDrawIndexed: f(1), cmdBindPipeline: f(2), cmdBindDescriptorSets: f(3),
		cmdBindVertexBuffers: f(4), cmdBindIndexBuffer: f(5), cmdSetViewport: f(6), cmdSetScissor: f(7),
		cmdSetBlendConstants: f(8), cmdSetStencilReference: f(9), cmdBeginRenderPass: f(10),
		cmdEndRenderPass: f(11), cmdDrawIndirect: f(12), cmdDrawIndexedIndirect: f(13),
		cmdDrawIndirectCount: f(14), cmdDrawIndexedIndirectCount: f(15), cmdExecuteCommands: f(16),
		cmdWriteTimestamp: f(17),
	}
	l := NewCmdList(cmds)
	l.SetHold(true)
	const cb = CommandBuffer(0xCB)
	clears := []ClearValue{{1}, {2}}
	l.BeginRenderPass(cb, &RenderPassBeginInfo{RenderPass: 5, ClearValueCount: 2, PClearValues: &clears[0]}, 1)
	l.BindPipeline(cb, 0, 0x77)
	l.BindDescriptorSet(cb, 0, 0x88, 2, 0x99, []uint32{256, 512})
	l.BindVertexBuffer(cb, 3, 0xB0, 64)
	l.BindIndexBuffer(cb, 0xB1, 16, 1)
	l.SetViewport(cb, Viewport{Width: 640})
	l.SetScissor(cb, Rect2D{Extent: Extent2D{Width: 8}})
	l.SetBlendConstants(cb, [4]float32{0.5})
	l.SetStencilReference(cb, 3, 9)
	l.Draw(cb, 3, 1, 0, 0)
	l.DrawIndexed(cb, 6, 2, 1, -4, 7)
	l.DrawIndirect(cb, 0xB2, 8, 1, 16)
	l.DrawIndexedIndirect(cb, 0xB3, 8, 2, 20)
	l.DrawIndirectCount(cb, 0xB4, 0, 0xB5, 4, 10, 16)
	l.DrawIndexedIndirectCount(cb, 0xB6, 0, 0xB7, 4, 10, 20)
	l.ExecuteCommands(cb, 0xC2)
	l.WriteTimestamp(cb, 1, 0xD0, 3)
	l.EndRenderPass(cb)

	c := l.chunks[0]
	type want struct {
		fn   int
		args []uintptr // nil entries: pointer arguments, checked below
	}
	const P = ^uintptr(0) // a pointer argument
	wants := []want{
		{10, []uintptr{0xCB, P, 1}},
		{2, []uintptr{0xCB, 0, 0x77}},
		{3, []uintptr{0xCB, 0, 0x88, 2, 1, P, 2, P}},
		{4, []uintptr{0xCB, 3, 1, P, P}},
		{5, []uintptr{0xCB, 0xB1, 16, 1}},
		{6, []uintptr{0xCB, 0, 1, P}},
		{7, []uintptr{0xCB, 0, 1, P}},
		{8, []uintptr{0xCB, P}},
		{9, []uintptr{0xCB, 3, 9}},
		{0, []uintptr{0xCB, 3, 1, 0, 0}},
		{1, []uintptr{0xCB, 6, 2, 1, 0xFFFF_FFFC, 7}},
		{12, []uintptr{0xCB, 0xB2, 8, 1, 16}},
		{13, []uintptr{0xCB, 0xB3, 8, 2, 20}},
		{14, []uintptr{0xCB, 0xB4, 0, 0xB5, 4, 10, 16}},
		{15, []uintptr{0xCB, 0xB6, 0, 0xB7, 4, 10, 20}},
		{16, []uintptr{0xCB, 1, P}},
		{17, []uintptr{0xCB, 1, 0xD0, 3}},
		{11, []uintptr{0xCB}},
	}
	if c.n != len(wants) {
		t.Fatalf("list holds %d records, want %d", c.n, len(wants))
	}
	lo, hi := uintptr(unsafe.Pointer(&c.data[0])), uintptr(unsafe.Pointer(&c.data[len(c.data)-1]))
	for i, w := range wants {
		call, ok := l.batchCall(&c.recs[i], c.data[:])
		if !ok || call.Fn != f(w.fn) {
			t.Errorf("record %d calls %p, want function %d", i, call.Fn, w.fn)
			continue
		}
		for j, a := range call.Args {
			var wa uintptr
			if j < len(w.args) {
				wa = w.args[j]
			}
			switch {
			case wa == P && (a < lo || a > hi):
				t.Errorf("record %d argument %d = %#x, want a pointer into the list's data", i, j, a)
			case wa != P && a != wa:
				t.Errorf("record %d argument %d = %#x, want %#x", i, j, a, wa)
			}
		}
	}

	// The copied begin info points at the copied clear values.
	begin, _ := l.batchCall(&c.recs[0], c.data[:])
	info := *(**RenderPassBeginInfo)(unsafe.Pointer(&begin.Args[1]))
	if info.RenderPass != 5 || unsafe.Slice(info.PClearValues, 2)[1][0] != 2 {
		t.Errorf("begin info = %+v, clear values not the copies", *info)
	}
	// The dynamic offsets argument points at the copied offsets.
	bind, _ := l.batchCall(&c.recs[2], c.data[:])
	if off := unsafe.Slice(*(**uint32)(unsafe.Pointer(&bind.Args[7])), 2); off[0] != 256 || off[1] != 512 {
		t.Errorf("dynamic offsets = %v, want [256 512]", off)
	}
	l.Discard()
}

// A command whose function the device did not load is left out of the
// batch, as its wrapper does nothing.
func TestCmdListBatchSkipsMissingFunctions(t *testing.T) {
	l := NewCmdList(&Commands{})
	l.SetHold(true)
	l.Draw(1, 3, 1, 0, 0)
	if _, ok := l.batchCall(&l.chunks[0].recs[0], l.chunks[0].data[:]); ok {
		t.Error("record with no loaded function is in the batch")
	}
	l.Flush() // must not call through a nil function
	if l.Pending() {
		t.Error("list still pending after Flush")
	}
}

// The compute commands batch as their wrappers call them, and the barrier
// becomes a vkCmdPipelineBarrier2 whose dependency info points at the
// recorded memory barrier.
func TestCmdListBatchComputeCalls(t *testing.T) {
	var fns [3]byte
	f := func(i int) unsafe.Pointer { return unsafe.Pointer(&fns[i]) }
	l := NewCmdList(&Commands{cmdDispatch: f(0), cmdDispatchIndirect: f(1), cmdPipelineBarrier2: f(2)})
	l.SetHold(true)
	const cb = CommandBuffer(0xCB)
	l.Dispatch(cb, 4, 5, 6)
	l.DispatchIndirect(cb, 0xB8, 12)
	l.MemoryBarrier2(cb, MemoryBarrier2{SrcStageMask: 1 << 11, SrcAccessMask: 1 << 6, DstStageMask: 1 << 11, DstAccessMask: 3 << 5})

	c := l.chunks[0]
	if c.n != 3 {
		t.Fatalf("list holds %d records, want 3", c.n)
	}
	dispatch, _ := l.batchCall(&c.recs[0], c.data[:])
	if dispatch.Fn != f(0) || dispatch.Args != [8]uintptr{0xCB, 4, 5, 6} {
		t.Errorf("dispatch = %p %v", dispatch.Fn, dispatch.Args)
	}
	indirect, _ := l.batchCall(&c.recs[1], c.data[:])
	if indirect.Fn != f(1) || indirect.Args != [8]uintptr{0xCB, 0xB8, 12} {
		t.Errorf("dispatch indirect = %p %v", indirect.Fn, indirect.Args)
	}
	barrier, _ := l.batchCall(&c.recs[2], c.data[:])
	if barrier.Fn != f(2) || barrier.Args[0] != 0xCB || barrier.Args[2] != 0 {
		t.Fatalf("barrier = %p %v", barrier.Fn, barrier.Args)
	}
	info := *(**DependencyInfo)(unsafe.Pointer(&barrier.Args[1]))
	if info.SType != StructureTypeDependencyInfo || info.MemoryBarrierCount != 1 ||
		info.BufferMemoryBarrierCount != 0 || info.ImageMemoryBarrierCount != 0 {
		t.Fatalf("dependency info = %+v", *info)
	}
	mb := info.PMemoryBarriers
	if mb.SType != StructureTypeMemoryBarrier2 || mb.SrcStageMask != 1<<11 || mb.SrcAccessMask != 1<<6 ||
		mb.DstStageMask != 1<<11 || mb.DstAccessMask != 3<<5 {
		t.Errorf("memory barrier = %+v", *mb)
	}
	lo, hi := uintptr(unsafe.Pointer(&c.data[0])), uintptr(unsafe.Pointer(&c.data[len(c.data)-1]))
	if p := uintptr(unsafe.Pointer(mb)); p < lo || p > hi {
		t.Errorf("memory barrier at %#x, not in the list's data", p)
	}
	l.Discard()
}

// The synchronization2 structs hold 64-bit masks (VkFlags64): a 32-bit Go
// field shifts every member after it, and the driver reads garbage stages
// and accesses. Sizes and offsets are those of the C structs on 64-bit
// platforms.
func TestSynchronization2Layout(t *testing.T) {
	var mb MemoryBarrier2
	if got := unsafe.Sizeof(mb); got != 48 {
		t.Errorf("sizeof(VkMemoryBarrier2) = %d, want 48", got)
	}
	if got := unsafe.Offsetof(mb.DstAccessMask); got != 40 {
		t.Errorf("offsetof(VkMemoryBarrier2.dstAccessMask) = %d, want 40", got)
	}
	var info DependencyInfo
	if got := unsafe.Sizeof(info); got != 64 {
		t.Errorf("sizeof(VkDependencyInfo) = %d, want 64", got)
	}
	if got := unsafe.Offsetof(info.PMemoryBarriers); got != 24 {
		t.Errorf("offsetof(VkDependencyInfo.pMemoryBarriers) = %d, want 24", got)
	}
}

// Chunks counts the chunks in use, so a compute pass can flush before it
// holds too many.
func TestCmdListChunks(t *testing.T) {
	l := NewCmdList(&Commands{})
	if n := l.Chunks(); n != 0 {
		t.Fatalf("empty list uses %d chunks", n)
	}
	l.SetHold(true)
	for range cmdChunkRecords + 1 {
		l.Dispatch(1, 1, 1, 1)
	}
	if n := l.Chunks(); n != 2 {
		t.Errorf("%d calls use %d chunks, want 2", cmdChunkRecords+1, n)
	}
	l.Flush() // no function loaded: nothing is called
	if n := l.Chunks(); n != 0 {
		t.Errorf("flushed list uses %d chunks", n)
	}
}

// Buffer and image barriers become vkCmdPipelineBarrier2 calls whose
// dependency info points at the recorded copies. A list longer than
// barriersPerRecord is split over several calls that keep the barriers in
// order.
func TestCmdListBatchPipelineBarrier2(t *testing.T) {
	var fn byte
	l := NewCmdList(&Commands{cmdPipelineBarrier2: unsafe.Pointer(&fn)})
	l.SetHold(true)
	const cb = CommandBuffer(0xCB)
	const nb, ni = barriersPerRecord + 3, 2
	buffers := make([]BufferMemoryBarrier2, nb)
	for i := range buffers {
		buffers[i] = BufferMemoryBarrier2{SType: StructureTypeBufferMemoryBarrier2, DstAccessMask: 1 << 5, Buffer: Buffer(i + 1), Size: 256}
	}
	images := make([]ImageMemoryBarrier2, ni)
	for i := range images {
		images[i] = ImageMemoryBarrier2{SType: StructureTypeImageMemoryBarrier2, NewLayout: ImageLayoutGeneral, Image: Image(i + 100)}
	}
	l.PipelineBarrier2(cb, buffers, images)

	c := l.chunks[0]
	if c.n != 2 {
		t.Fatalf("list holds %d records, want 2", c.n)
	}
	var gotBuffers []BufferMemoryBarrier2
	var gotImages []ImageMemoryBarrier2
	lo, hi := uintptr(unsafe.Pointer(&c.data[0])), uintptr(unsafe.Pointer(&c.data[len(c.data)-1]))
	inData := func(p unsafe.Pointer) bool { return uintptr(p) >= lo && uintptr(p) <= hi }
	for i := range c.n {
		call, ok := l.batchCall(&c.recs[i], c.data[:])
		if !ok || call.Fn != unsafe.Pointer(&fn) || call.Args[0] != 0xCB || call.Args[2] != 0 {
			t.Fatalf("call %d = %p %v", i, call.Fn, call.Args)
		}
		info := *(**DependencyInfo)(unsafe.Pointer(&call.Args[1]))
		if info.SType != StructureTypeDependencyInfo || info.MemoryBarrierCount != 0 {
			t.Fatalf("call %d: dependency info = %+v", i, *info)
		}
		if n := info.BufferMemoryBarrierCount; n > 0 {
			if !inData(unsafe.Pointer(info.PBufferMemoryBarriers)) {
				t.Errorf("call %d: buffer barriers not in the list's data", i)
			}
			gotBuffers = append(gotBuffers, unsafe.Slice(info.PBufferMemoryBarriers, n)...)
		}
		if n := info.ImageMemoryBarrierCount; n > 0 {
			if !inData(unsafe.Pointer(info.PImageMemoryBarriers)) {
				t.Errorf("call %d: image barriers not in the list's data", i)
			}
			gotImages = append(gotImages, unsafe.Slice(info.PImageMemoryBarriers, n)...)
		}
	}
	if len(gotBuffers) != nb || len(gotImages) != ni {
		t.Fatalf("calls carry %d buffer and %d image barriers, want %d and %d", len(gotBuffers), len(gotImages), nb, ni)
	}
	for i, b := range gotBuffers {
		if b != buffers[i] {
			t.Errorf("buffer barrier %d = %+v, want %+v", i, b, buffers[i])
		}
	}
	for i, b := range gotImages {
		if b != images[i] {
			t.Errorf("image barrier %d = %+v, want %+v", i, b, images[i])
		}
	}
	l.Discard()
}

// The barrier structs of synchronization2 have the sizes and offsets of the
// C structs on 64-bit platforms.
func TestSynchronization2BarrierLayout(t *testing.T) {
	var b BufferMemoryBarrier2
	if got := unsafe.Sizeof(b); got != 80 {
		t.Errorf("sizeof(VkBufferMemoryBarrier2) = %d, want 80", got)
	}
	if got := unsafe.Offsetof(b.Buffer); got != 56 {
		t.Errorf("offsetof(VkBufferMemoryBarrier2.buffer) = %d, want 56", got)
	}
	var img ImageMemoryBarrier2
	if got := unsafe.Sizeof(img); got != 96 {
		t.Errorf("sizeof(VkImageMemoryBarrier2) = %d, want 96", got)
	}
	if got := unsafe.Offsetof(img.Image); got != 64 {
		t.Errorf("offsetof(VkImageMemoryBarrier2.image) = %d, want 64", got)
	}
	var info DependencyInfo
	if got := unsafe.Offsetof(info.PImageMemoryBarriers); got != 56 {
		t.Errorf("offsetof(VkDependencyInfo.pImageMemoryBarriers) = %d, want 56", got)
	}
}

func TestPrepareBatchCompactsMissingAcrossChunks(t *testing.T) {
	var fn byte
	l := NewCmdList(&Commands{cmdDraw: unsafe.Pointer(&fn)})
	l.SetHold(true)
	for i := range cmdChunkRecords + 3 {
		l.Dispatch(5, 8, 9, 10) // not loaded
		l.Draw(5, uint32(i), 1, 2, 3)
	}
	b := l.prepareBatch()
	if len(b) != cmdChunkRecords+3 {
		t.Fatalf("batch length = %d", len(b))
	}
	for i, call := range b {
		if call.Fn != unsafe.Pointer(&fn) || call.Args != [8]uintptr{5, uintptr(i), 1, 2, 3} || call.FixedArgs != 0 {
			t.Fatalf("call %d = %+v", i, call)
		}
	}
	l.Discard()
	l.Draw(9, 4, 1, 0, 0)
	b = l.prepareBatch()
	if len(b) != 1 || b[0].Args != [8]uintptr{9, 4, 1} {
		t.Fatalf("reused batch = %+v", b)
	}
}

func TestExtendMemoryBarrier2Boundaries(t *testing.T) {
	l := NewCmdList(&Commands{})
	l.SetHold(true)
	if l.ExtendMemoryBarrier2(2, 4, 8) {
		t.Fatal("extended an empty list")
	}
	l.MemoryBarrier2(2, MemoryBarrier2{SrcStageMask: 1, DstStageMask: 2, SrcAccessMask: 1, DstAccessMask: 2})
	if l.ExtendMemoryBarrier2(3, 4, 8) || !l.ExtendMemoryBarrier2(2, 4, 8) {
		t.Fatal("extension did not respect command buffer identity")
	}
	c := l.chunks[0]
	b := at[MemoryBarrier2](c.data[:], uint32(wordsOf[DependencyInfo]()))
	if b.SrcStageMask != 5 || b.DstStageMask != 6 || b.SrcAccessMask != 9 || b.DstAccessMask != 10 {
		t.Fatalf("lost dependency masks: %+v", b)
	}
	l.Dispatch(2, 1, 1, 1)
	if l.ExtendMemoryBarrier2(2, 4, 8) {
		t.Fatal("extended across a dispatch")
	}
	l.MemoryBarrier2(2, MemoryBarrier2{})
	l.SetHold(false)
	if l.ExtendMemoryBarrier2(2, 4, 8) {
		t.Fatal("extended while recording immediate calls")
	}
}

func BenchmarkPrepareDrawBatch(b *testing.B) {
	var fn byte
	l := NewCmdList(&Commands{cmdDraw: unsafe.Pointer(&fn)})
	l.SetHold(true)
	for b.Loop() {
		for range 1000 {
			l.Draw(1, 3, 1, 0, 0)
		}
		clear(l.prepareBatch())
		l.Discard()
	}
}

func BenchmarkPrepareMaterialBatch(b *testing.B) {
	var fn byte
	p := unsafe.Pointer(&fn)
	l := NewCmdList(&Commands{cmdDraw: p, cmdDrawIndexed: p, cmdBindDescriptorSets: p})
	l.SetHold(true)
	b.ReportAllocs()
	for b.Loop() {
		for i := range 512 {
			l.BindDescriptorSet(1, PipelineBindPointGraphics, 2, 0, DescriptorSet(1+i%16), nil)
			if i%2 == 0 {
				l.Draw(1, 3, 1, 0, 0)
			} else {
				l.DrawIndexed(1, 6, 1, 0, -2, 0)
			}
		}
		clear(l.prepareBatch())
		l.Discard()
	}
}

// Reuse slots with all eight arguments populated. The shorter draw calls and
// the static binding must never inherit offset counts or pointers.
func TestPrepareBatchReusesDynamicBindings(t *testing.T) {
	var fn byte
	p := unsafe.Pointer(&fn)
	l := NewCmdList(&Commands{cmdDraw: p, cmdDrawIndexed: p, cmdBindDescriptorSets: p})
	l.SetHold(true)
	for range 3 {
		l.BindDescriptorSet(7, PipelineBindPointGraphics, 2, 1, 3, []uint32{512})
	}
	for _, call := range l.prepareBatch() {
		if call.Args[6] != 1 || call.Args[7] == 0 {
			t.Fatalf("missing dynamic offset in %+v", call)
		}
	}
	l.Discard()
	l.Draw(8, 3, 2, 1, 9)
	l.DrawIndexed(9, 4, 3, 2, -1, 8)
	l.BindDescriptorSet(10, PipelineBindPointGraphics, 4, 2, 6, nil)
	calls := l.prepareBatch()
	if len(calls) != 3 || calls[0].Args != [8]uintptr{8, 3, 2, 1, 9} ||
		calls[1].Args != [8]uintptr{9, 4, 3, 2, 0xffffffff, 8} {
		t.Fatalf("draw calls after reuse = %+v", calls)
	}
	set := &l.chunks[0].data[0]
	if *set != 6 || calls[2].Args != [8]uintptr{10, 0, 4, 2, 1, uintptr(unsafe.Pointer(set))} {
		t.Fatalf("static binding after reuse = %+v", calls[2])
	}
}

func BenchmarkPrepareIndirectBatch(b *testing.B) {
	var fn byte
	p := unsafe.Pointer(&fn)
	l := NewCmdList(&Commands{
		cmdDrawIndirect: p, cmdDrawIndexedIndirect: p,
		cmdDrawIndirectCount: p, cmdDrawIndexedIndirectCount: p,
	})
	l.SetHold(true)
	b.ReportAllocs()
	for b.Loop() {
		for i := range 256 {
			offset := DeviceSize(i * 20)
			l.DrawIndirect(1, 2, offset, 1, 16)
			l.DrawIndexedIndirect(1, 2, offset, 1, 20)
			l.DrawIndirectCount(1, 2, offset, 3, 4, 8, 16)
			l.DrawIndexedIndirectCount(1, 2, offset, 3, 4, 8, 20)
		}
		clear(l.prepareBatch())
		l.Discard()
	}
}

func BenchmarkPrepareShortPasses(b *testing.B) {
	var fn byte
	p := unsafe.Pointer(&fn)
	l := NewCmdList(&Commands{
		cmdBeginRenderPass: p, cmdBindPipeline: p, cmdBindIndexBuffer: p,
		cmdDrawIndexed: p, cmdEndRenderPass: p,
	})
	l.SetHold(true)
	b.ReportAllocs()
	for b.Loop() {
		for range 16 {
			l.BeginRenderPass(1, &RenderPassBeginInfo{RenderPass: 2, Framebuffer: 3}, 0)
			l.BindPipeline(1, PipelineBindPointGraphics, 4)
			l.BindIndexBuffer(1, 5, 0, 1)
			l.DrawIndexed(1, 6, 1, 0, 0, 0)
			l.EndRenderPass(1)
			clear(l.prepareBatch())
			l.Discard()
		}
	}
}

func BenchmarkPrepareIndexedBatch(b *testing.B) {
	var fn byte
	l := NewCmdList(&Commands{cmdDrawIndexed: unsafe.Pointer(&fn)})
	l.SetHold(true)
	for b.Loop() {
		for i := range 1024 {
			l.DrawIndexed(1, 3, 1, uint32(i*3), -1, 0)
		}
		clear(l.prepareBatch())
		l.Discard()
	}
}
