//go:build !(js && wasm)

package vk

import (
	"testing"
	"unsafe"
)

// replayed is one call a CmdList made, as the test replay hook saw it.
type replayed struct {
	rec  cmdRecord
	data []uint64 // the record's data words, copied
}

// newTestList returns a list whose Flush hands each record to the returned
// slice instead of the driver.
func newTestList(words int) (*CmdList, *[]replayed) {
	l := NewCmdList(&Commands{})
	var got []replayed
	l.replay = func(r *cmdRecord, data []uint64) {
		got = append(got, replayed{rec: *r, data: append([]uint64(nil), data[r.data:r.data+uint32(words)]...)})
	}
	return l, &got
}

// Without holding, a list records nothing: every call goes to the driver at
// once (here a Commands with nothing loaded, so nowhere).
func TestCmdListWithoutHoldRecordsNothing(t *testing.T) {
	l, got := newTestList(0)
	l.Draw(1, 3, 1, 0, 0)
	l.BindDescriptorSet(1, PipelineBindPointGraphics, 2, 0, 3, []uint32{256})
	if l.Pending() {
		t.Fatal("list not holding has calls pending")
	}
	l.Flush()
	if len(*got) != 0 {
		t.Fatalf("Flush replayed %d calls of a list that was not holding", len(*got))
	}
}

// A holding list grows by chunks and makes no call until Flush, which then
// replays every call once, in order, and leaves the list empty.
func TestCmdListHoldKeepsOrderAcrossChunks(t *testing.T) {
	l, got := newTestList(0)
	l.SetHold(true)
	const total = cmdChunkRecords*3 + 5
	for i := range total {
		l.Draw(7, uint32(i), 1, 0, 0)
	}
	if len(*got) != 0 {
		t.Fatalf("holding list replayed %d calls before Flush", len(*got))
	}
	if len(l.chunks) != 4 {
		t.Errorf("list has %d chunks, want 4", len(l.chunks))
	}
	l.Flush()
	if len(*got) != total {
		t.Fatalf("Flush replayed %d calls, want %d", len(*got), total)
	}
	for i, r := range *got {
		if r.rec.op != opDraw || r.rec.cb != 7 || r.rec.args[0] != uint64(i) {
			t.Fatalf("call %d = %+v, want draw %d on command buffer 7", i, r.rec, i)
		}
	}
	if l.Pending() || l.cur != 0 {
		t.Error("list not empty after Flush")
	}
}

// A chunk also ends when its data words run out before its records do.
func TestCmdListDataFillsChunk(t *testing.T) {
	l, got := newTestList(0)
	l.SetHold(true)
	offsets := make([]uint32, 30) // 1 + 15 data words per call
	const total = cmdChunkWords/16 + 3
	for i := range total {
		l.BindDescriptorSet(1, PipelineBindPointGraphics, 2, uint32(i), 3, offsets)
	}
	if len(l.chunks) != 2 {
		t.Errorf("list has %d chunks, want 2", len(l.chunks))
	}
	l.Flush()
	if len(*got) != total {
		t.Fatalf("Flush replayed %d calls, want %d", len(*got), total)
	}
	for i, r := range *got {
		if r.rec.args[2] != uint64(i) {
			t.Fatalf("call %d bound set index %d", i, r.rec.args[2])
		}
	}
}

// Recording copies what pointer arguments point to, so the caller may reuse
// its values as soon as the method returns.
func TestCmdListCopiesPointees(t *testing.T) {
	l, got := newTestList(3)
	l.SetHold(true)
	offsets := []uint32{256, 512, 768}
	l.BindDescriptorSet(1, PipelineBindPointGraphics, 9, 2, 0xABCD, offsets)
	offsets[0], offsets[1], offsets[2] = 0, 0, 0
	l.Flush()
	r := (*got)[0]
	if r.rec.op != opBindDescriptorSet || r.rec.args[1] != 9 || r.rec.args[2] != 2 || r.rec.args[3] != 3 {
		t.Fatalf("recorded %+v", r.rec)
	}
	if DescriptorSet(r.data[0]) != 0xABCD {
		t.Errorf("descriptor set = %#x, want 0xABCD", r.data[0])
	}
	if o := unsafe.Slice((*uint32)(unsafe.Pointer(&r.data[1])), 3); o[0] != 256 || o[1] != 512 || o[2] != 768 {
		t.Errorf("dynamic offsets = %v, want [256 512 768]", o)
	}
}

// BeginRenderPass copies the begin info and its clear values; the copy does
// not point at the caller's clear values.
func TestCmdListBeginRenderPassCopiesInfo(t *testing.T) {
	infoWords, clearWords := wordsOf[RenderPassBeginInfo](), wordsOf[ClearValue]()
	l, got := newTestList(infoWords + 2*clearWords)
	l.SetHold(true)
	clears := []ClearValue{{1}, {2}}
	info := RenderPassBeginInfo{RenderPass: 5, Framebuffer: 6, ClearValueCount: 2, PClearValues: &clears[0]}
	l.BeginRenderPass(3, &info, SubpassContentsInline)
	info.RenderPass, clears[0][0], clears[1][0] = 0, 0, 0
	l.Flush()
	r := (*got)[0]
	copied := at[RenderPassBeginInfo](r.data, 0)
	if copied.RenderPass != 5 || copied.Framebuffer != 6 || copied.ClearValueCount != 2 || copied.PClearValues != nil {
		t.Fatalf("copied begin info = %+v", *copied)
	}
	c := unsafe.Slice(at[ClearValue](r.data, uint32(infoWords)), 2)
	if c[0][0] != 1 || c[1][0] != 2 {
		t.Errorf("copied clear values start %v and %v, want 1 and 2", c[0][0], c[1][0])
	}
}

// Discard drops recorded calls without replaying them.
func TestCmdListDiscard(t *testing.T) {
	l, got := newTestList(0)
	l.SetHold(true)
	for range cmdChunkRecords + 1 {
		l.EndRenderPass(1)
	}
	l.Discard()
	l.Flush()
	if len(*got) != 0 || l.Pending() {
		t.Fatalf("discarded list replayed %d calls", len(*got))
	}
}

// Rebinding a list with calls pending to another device's commands would
// make them through the wrong device.
func TestCmdListBindPendingPanics(t *testing.T) {
	l, _ := newTestList(0)
	l.SetHold(true)
	l.Draw(1, 3, 1, 0, 0)
	defer func() {
		if recover() == nil {
			t.Fatal("Bind with calls pending did not panic")
		}
	}()
	l.Bind(&Commands{})
}

// No method allocates, holding or not: what a call's pointer arguments point
// to is copied into the list, so the caller's values, here all locals of
// the measured function, stay on its stack.
func TestCmdListCallsDoNotAllocate(t *testing.T) {
	l := NewCmdList(&Commands{})
	calls := func() {
		var clears [2]ClearValue
		info := RenderPassBeginInfo{SType: StructureTypeRenderPassBeginInfo, ClearValueCount: 2, PClearValues: &clears[0]}
		l.BeginRenderPass(1, &info, SubpassContentsInline)
		l.SetViewport(1, Viewport{Width: 1, Height: 1})
		l.SetScissor(1, Rect2D{Extent: Extent2D{Width: 1, Height: 1}})
		l.SetBlendConstants(1, [4]float32{1, 1, 1, 1})
		l.SetStencilReference(1, StencilFaceFlags(StencilFaceFrontAndBack), 0)
		l.BindPipeline(1, PipelineBindPointGraphics, 2)
		l.BindDescriptorSet(1, PipelineBindPointGraphics, 3, 0, 4, []uint32{256})
		l.BindVertexBuffer(1, 0, 5, 16)
		l.BindIndexBuffer(1, 5, 0, IndexTypeUint16)
		l.Draw(1, 3, 1, 0, 0)
		l.ExecuteCommands(1, 6)
		l.EndRenderPass(1)
		l.WriteTimestamp(1, PipelineStageBottomOfPipeBit, 7, 0)
		l.MemoryBarrier2(1, MemoryBarrier2{})
		l.Flush()
	}
	for _, hold := range []bool{false, true} {
		l.SetHold(hold)
		calls() // grows the list's chunks and copies once
		if n := testing.AllocsPerRun(100, calls); n != 0 {
			t.Errorf("hold %v: %v allocations per run of calls, want 0", hold, n)
		}
	}
}

func TestDescriptorSetReuseWithoutOffsets(t *testing.T) {
	l, got := newTestList(1)
	l.SetHold(true)
	l.BindDescriptorSet(1, PipelineBindPointCompute, 2, 3, 4, []uint32{8, 16})
	l.Discard()
	for i := range cmdChunkRecords + 2 {
		l.BindDescriptorSet(5, PipelineBindPointGraphics, 6, 7, DescriptorSet(i+8), nil)
	}
	l.Flush()
	if len(*got) != cmdChunkRecords+2 {
		t.Fatalf("lost calls at chunk boundary: %d", len(*got))
	}
	for i, r := range *got {
		if r.rec.op != opBindDescriptorSet || r.rec.cb != 5 || r.rec.args != [7]uint64{uint64(PipelineBindPointGraphics), 6, 7} || r.data[0] != uint64(i+8) {
			t.Fatalf("binding %d: %+v", i, r)
		}
	}
}
