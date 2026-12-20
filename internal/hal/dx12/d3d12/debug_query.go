// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package d3d12

import (
	"syscall"
	"unsafe"
)

// BeginQuery starts a query (an occlusion query; timestamps only end).
func (c *ID3D12GraphicsCommandList) BeginQuery(queryHeap *ID3D12QueryHeap, queryType D3D12_QUERY_TYPE, index uint32) {
	_, _, _ = syscall.Syscall6(
		c.vtbl.BeginQuery,
		4,
		uintptr(unsafe.Pointer(c)),
		uintptr(unsafe.Pointer(queryHeap)),
		uintptr(queryType),
		uintptr(index),
		0, 0,
	)
}

// BeginEvent opens a PIX event region. metadata 0 (WINPIX_EVENT_UNICODE_VERSION)
// marks data as a NUL-terminated UTF-16 string of size bytes, which PIX,
// RenderDoc and the debug layer show as the region's name.
func (c *ID3D12GraphicsCommandList) BeginEvent(metadata uint32, data unsafe.Pointer, size uint32) {
	_, _, _ = syscall.Syscall6(
		c.vtbl.BeginEvent,
		4,
		uintptr(unsafe.Pointer(c)),
		uintptr(metadata),
		uintptr(data),
		uintptr(size),
		0, 0,
	)
}

// EndEvent closes the PIX event region opened last.
func (c *ID3D12GraphicsCommandList) EndEvent() {
	_, _, _ = syscall.Syscall(
		c.vtbl.EndEvent,
		1,
		uintptr(unsafe.Pointer(c)),
		0, 0,
	)
}

// SetMarker inserts a PIX marker; metadata, data and size are as for
// BeginEvent.
func (c *ID3D12GraphicsCommandList) SetMarker(metadata uint32, data unsafe.Pointer, size uint32) {
	_, _, _ = syscall.Syscall6(
		c.vtbl.SetMarker,
		4,
		uintptr(unsafe.Pointer(c)),
		uintptr(metadata),
		uintptr(data),
		uintptr(size),
		0, 0,
	)
}
