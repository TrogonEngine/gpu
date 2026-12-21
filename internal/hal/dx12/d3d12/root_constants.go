// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package d3d12

import (
	"syscall"
	"unsafe"
)

// SetGraphicsRoot32BitConstants sets num 32-bit values of the root constants
// at rootParameterIndex, from srcData, starting at destOffsetIn32BitValues.
// D3D12 copies the values into the command list.
func (c *ID3D12GraphicsCommandList) SetGraphicsRoot32BitConstants(rootParameterIndex, num uint32, srcData *uint32, destOffsetIn32BitValues uint32) {
	_, _, _ = syscall.Syscall6(
		c.vtbl.SetGraphicsRoot32BitConstants,
		5,
		uintptr(unsafe.Pointer(c)),
		uintptr(rootParameterIndex),
		uintptr(num),
		uintptr(unsafe.Pointer(srcData)),
		uintptr(destOffsetIn32BitValues),
		0,
	)
}

// SetComputeRoot32BitConstants is SetGraphicsRoot32BitConstants for the
// compute root signature.
func (c *ID3D12GraphicsCommandList) SetComputeRoot32BitConstants(rootParameterIndex, num uint32, srcData *uint32, destOffsetIn32BitValues uint32) {
	_, _, _ = syscall.Syscall6(
		c.vtbl.SetComputeRoot32BitConstants,
		5,
		uintptr(unsafe.Pointer(c)),
		uintptr(rootParameterIndex),
		uintptr(num),
		uintptr(unsafe.Pointer(srcData)),
		uintptr(destOffsetIn32BitValues),
		0,
	)
}
