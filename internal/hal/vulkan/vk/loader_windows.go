//go:build windows

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vk

import (
	"unsafe"

	"runtime/native"
	"runtime/native/types"
)

var vulkanLib unsafe.Pointer
var procSignature types.CallInterface

func openVulkan(name string) (unsafe.Pointer, error) {
	// Both Vulkan resolvers have the same (handle, const char*) ABI.
	if err := native.Prepare(&procSignature, types.DefaultCall, types.PointerTypeDescriptor,
		[]*types.TypeDescriptor{types.UInt64TypeDescriptor, types.PointerTypeDescriptor}); err != nil {
		return nil, err
	}
	lib, err := native.LoadLibrary(name)
	if err != nil {
		return nil, err
	}
	addr, err := native.GetSymbol(lib, "vkGetInstanceProcAddr")
	if err != nil {
		_ = native.FreeLibrary(lib)
		return nil, err
	}
	vulkanLib = lib
	return addr, nil
}

func resolveProc(fn unsafe.Pointer, handle uint64, name string) unsafe.Pointer {
	cname := make([]byte, len(name)+1)
	copy(cname, name)
	namePtr := unsafe.Pointer(&cname[0])
	args := [2]unsafe.Pointer{unsafe.Pointer(&handle), unsafe.Pointer(&namePtr)}
	var result unsafe.Pointer
	_, _ = native.Call(&procSignature, fn, unsafe.Pointer(&result), args[:])
	return result
}

func closeVulkan() error {
	err := native.FreeLibrary(vulkanLib)
	vulkanLib = nil
	return err
}
