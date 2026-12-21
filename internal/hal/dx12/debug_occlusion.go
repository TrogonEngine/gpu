// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"unicode/utf16"
	"unsafe"

	"github.com/trogonengine/gpu/internal/hal/dx12/d3d12"
)

// Debug groups and markers are PIX events on the command list
// (BeginEvent/EndEvent/SetMarker with a UTF-16 name, as Rust wgpu-hal
// dx12/command.rs begin_debug_marker does), shown by PIX and RenderDoc.
// Occlusion queries are BeginQuery/EndQuery of a binary occlusion query heap
// (Device.CreateQuerySet), resolved by ResolveQuerySet to one uint64 per
// query: 1 when any sample passed, else 0. D3D12 queries need no reset.

// pixEventUnicode is WINPIX_EVENT_UNICODE_VERSION: the event data is a
// NUL-terminated UTF-16 string.
const pixEventUnicode = 0

// marker returns label as a NUL-terminated UTF-16 string and its size in
// bytes.
func marker(label string) ([]uint16, uint32) {
	wide := append(utf16.Encode([]rune(label)), 0)
	return wide, uint32(len(wide) * 2)
}

// BeginDebugMarker opens a PIX event region named label.
func (e *CommandEncoder) BeginDebugMarker(label string) {
	if e.isRecording && e.cmdList != nil {
		wide, size := marker(label)
		e.cmdList.BeginEvent(pixEventUnicode, unsafe.Pointer(&wide[0]), size)
	}
}

// EndDebugMarker closes the PIX event region opened last.
func (e *CommandEncoder) EndDebugMarker() {
	if e.isRecording && e.cmdList != nil {
		e.cmdList.EndEvent()
	}
}

// InsertDebugMarker inserts a PIX marker named label.
func (e *CommandEncoder) InsertDebugMarker(label string) {
	if e.isRecording && e.cmdList != nil {
		wide, size := marker(label)
		e.cmdList.SetMarker(pixEventUnicode, unsafe.Pointer(&wide[0]), size)
	}
}

// BeginDebugMarker opens a PIX event region in the pass.
func (e *RenderPassEncoder) BeginDebugMarker(label string) { e.encoder.BeginDebugMarker(label) }

// EndDebugMarker closes the PIX event region opened last in the pass.
func (e *RenderPassEncoder) EndDebugMarker() { e.encoder.EndDebugMarker() }

// InsertDebugMarker inserts a PIX marker in the pass.
func (e *RenderPassEncoder) InsertDebugMarker(label string) { e.encoder.InsertDebugMarker(label) }

// BeginDebugMarker opens a PIX event region in the pass.
func (e *ComputePassEncoder) BeginDebugMarker(label string) { e.encoder.BeginDebugMarker(label) }

// EndDebugMarker closes the PIX event region opened last in the pass.
func (e *ComputePassEncoder) EndDebugMarker() { e.encoder.EndDebugMarker() }

// InsertDebugMarker inserts a PIX marker in the pass.
func (e *ComputePassEncoder) InsertDebugMarker(label string) { e.encoder.InsertDebugMarker(label) }

// occlusionHeap returns the pass's occlusion query heap and query type, nil
// when the pass has none.
func (e *RenderPassEncoder) occlusionHeap() (*d3d12.ID3D12QueryHeap, d3d12.D3D12_QUERY_TYPE) {
	if e.desc == nil || !e.encoder.isRecording || e.encoder.cmdList == nil {
		return nil, 0
	}
	qs, ok := e.desc.OcclusionQuerySet.(*QuerySet)
	if !ok || qs == nil || qs.raw == nil {
		return nil, 0
	}
	return qs.raw, qs.rawTy
}

// BeginOcclusionQuery begins query index of the pass's occlusion heap.
func (e *RenderPassEncoder) BeginOcclusionQuery(index uint32) {
	if heap, ty := e.occlusionHeap(); heap != nil {
		e.encoder.cmdList.BeginQuery(heap, ty, index)
	}
}

// EndOcclusionQuery ends query index of the pass's occlusion heap.
func (e *RenderPassEncoder) EndOcclusionQuery(index uint32) {
	if heap, ty := e.occlusionHeap(); heap != nil {
		e.encoder.cmdList.EndQuery(heap, ty, index)
	}
}
