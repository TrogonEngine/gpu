//go:build !(js && wasm)

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

// Package vk provides Pure Go Vulkan bindings using Trogon Native for FFI calls.
//
// # Trogon Native Calling Convention
//
// CRITICAL: Trogon Native expects args[] to contain pointers to WHERE argument values are stored,
// NOT the values themselves. This applies to ALL argument types, including pointers.
//
// For scalar types (uint32, uint64, etc.):
//
//	var value uint64 = 42
//	args[i] = unsafe.Pointer(&value)  // ✓ Correct: pointer to value storage
//
// For pointer types (const char*, void*, etc.):
//
//	ptr := unsafe.Pointer(&data[0])   // This IS the pointer value
//	args[i] = unsafe.Pointer(&ptr)    // ✓ Correct: pointer TO the pointer
//
//	// WRONG: args[i] = unsafe.Pointer(&data[0])
//	// This passes the data address, but Trogon Native reads it AS IF it contains a pointer,
//	// interpreting the data bytes as a memory address → crash!
//
// native.Call reads each argument from the address in its argument slot.
//
// # Intel Driver Compatibility
//
// Intel drivers (Iris Xe, 12th Gen+) have known quirks:
//   - vkGetInstanceProcAddr(NULL, "vkGetDeviceProcAddr") returns NULL
//   - Use SetDeviceProcAddr(instance) after vkCreateInstance
//   - vkCreateGraphicsPipelines may return VK_SUCCESS with VK_NULL_HANDLE pipeline
//
// See: https://github.com/gogpu/wgpu/issues/24
package vk

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

var (
	vkGetInstanceProcAddr unsafe.Pointer
	vkGetDeviceProcAddr   unsafe.Pointer
	initOnce              sync.Once
	errInit               error
)

// vulkanLibraryName returns platform-specific Vulkan library name.
func vulkanLibraryName() string {
	return vulkanLibraryNameFor(runtime.GOOS)
}

func vulkanLibraryNameFor(goos string) string {
	switch goos {
	case "windows":
		return "vulkan-1.dll"
	case "darwin":
		return "libvulkan.dylib" // MoltenVK
	case "android":
		return "libvulkan.so"
	default: // linux, freebsd, etc.
		return "libvulkan.so.1"
	}
}

// Init loads the Vulkan library and initializes signatures.
// Safe to call multiple times - only first call does actual work.
func Init() error {
	initOnce.Do(func() {
		errInit = doInit()
	})
	return errInit
}

func doInit() error {
	var err error
	vkGetInstanceProcAddr, err = openVulkan(vulkanLibraryName())
	if err != nil {
		return fmt.Errorf("failed to initialize Vulkan loader %s: %w", vulkanLibraryName(), err)
	}
	if err = InitSignatures(); err != nil {
		_ = Close()
		return fmt.Errorf("failed to initialize signatures: %w", err)
	}
	return nil
}

// GetInstanceProcAddr returns function pointer for Vulkan instance function.
// Pass instance=0 for global functions (vkCreateInstance, vkEnumerateInstance*).
func GetInstanceProcAddr(instance Instance, name string) unsafe.Pointer {
	if vkGetInstanceProcAddr == nil {
		return nil
	}

	return resolveProc(vkGetInstanceProcAddr, uint64(instance), name)
}

// SetDeviceProcAddr sets the vkGetDeviceProcAddr function pointer.
// Must be called with a valid instance after vkCreateInstance.
// Some drivers (e.g., Intel) don't support loading vkGetDeviceProcAddr with instance=0.
func SetDeviceProcAddr(instance Instance) {
	if vkGetDeviceProcAddr == nil {
		vkGetDeviceProcAddr = GetInstanceProcAddr(instance, "vkGetDeviceProcAddr")
	}
}

// GetDeviceProcAddr returns function pointer for Vulkan device function.
func GetDeviceProcAddr(device Device, name string) unsafe.Pointer {
	if vkGetDeviceProcAddr == nil {
		// Try lazy load from global (may not work on all drivers)
		vkGetDeviceProcAddr = GetInstanceProcAddr(0, "vkGetDeviceProcAddr")
		if vkGetDeviceProcAddr == nil {
			return nil
		}
	}

	return resolveProc(vkGetDeviceProcAddr, uint64(device), name)
}

// InstanceProcAddr returns the loader's PFN_vkGetInstanceProcAddr as a
// uintptr, for the public HAL interop surface. It is 0 before Init.
func InstanceProcAddr() uintptr {
	return uintptr(vkGetInstanceProcAddr)
}

// DeviceProcAddr returns the loader's PFN_vkGetDeviceProcAddr as a uintptr. It
// is set by SetDeviceProcAddr after vkCreateInstance (some drivers, Intel's
// among them, do not resolve it with a null instance) and is 0 before that.
func DeviceProcAddr() uintptr {
	return uintptr(vkGetDeviceProcAddr)
}

// Close releases the Vulkan library. All users of borrowed function
// pointers and device resources must have stopped before Close.
func Close() error {
	if vkGetInstanceProcAddr == nil {
		return nil
	}
	if err := closeVulkan(); err != nil {
		return err
	}
	vkGetInstanceProcAddr = nil
	vkGetDeviceProcAddr = nil
	return nil
}
