//go:build linux

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vk

import (
	"math/bits"
	"runtime"
	"runtime/native"
	"sync"
	"syscall"
	"testing"
	"unsafe"
)

// A device can expose VK_EXT_external_memory_dma_buf for imports alone.
// Query the actual transfer buffer before requesting an export allocation.
func exportBufferFD(t *testing.T, c *Commands, instance Instance, pd PhysicalDevice, device Device, kind ExternalMemoryHandleTypeFlagBits) int32 {
	t.Helper()
	c.getPhysicalDeviceExternalBufferProperties = GetInstanceProcAddr(instance, "vkGetPhysicalDeviceExternalBufferProperties")
	if c.getPhysicalDeviceExternalBufferProperties == nil {
		t.Fatal("missing Vulkan 1.1 external buffer properties command")
	}
	query := PhysicalDeviceExternalBufferInfo{
		SType:      StructureTypePhysicalDeviceExternalBufferInfo,
		Usage:      BufferUsageFlags(BufferUsageTransferSrcBit),
		HandleType: kind,
	}
	props := ExternalBufferProperties{SType: StructureTypeExternalBufferProperties}
	c.GetPhysicalDeviceExternalBufferProperties(pd, &query, &props)
	features := props.ExternalMemoryProperties.ExternalMemoryFeatures
	need := ExternalMemoryFeatureFlags(ExternalMemoryFeatureExportableBit)
	if kind == ExternalMemoryHandleTypeDmaBufBitExt {
		need |= ExternalMemoryFeatureFlags(ExternalMemoryFeatureImportableBit)
	}
	if features&need != need {
		t.Skipf("external buffer handle %#x has features %#x, need %#x", kind, features, need)
	}

	external := ExternalMemoryBufferCreateInfo{
		SType:       StructureTypeExternalMemoryBufferCreateInfo,
		HandleTypes: ExternalMemoryHandleTypeFlags(kind),
	}
	info := BufferCreateInfo{
		SType: StructureTypeBufferCreateInfo,
		PNext: (*uintptr)(unsafe.Pointer(&external)),
		Size:  1 << 16,
		Usage: query.Usage,
	}
	var buffer Buffer
	if r := c.CreateBuffer(device, &info, nil, &buffer); r != Success {
		t.Fatalf("vkCreateBuffer: %d", r)
	}
	defer c.DestroyBuffer(device, buffer, nil)
	var req MemoryRequirements
	c.GetBufferMemoryRequirements(device, buffer, &req)
	if req.MemoryTypeBits == 0 {
		t.Fatal("no compatible memory for exportable buffer")
	}
	dedicated := MemoryDedicatedAllocateInfo{SType: StructureTypeMemoryDedicatedAllocateInfo, Buffer: buffer}
	export := ExportMemoryAllocateInfo{
		SType:       StructureTypeExportMemoryAllocateInfo,
		PNext:       (*uintptr)(unsafe.Pointer(&dedicated)),
		HandleTypes: external.HandleTypes,
	}
	alloc := MemoryAllocateInfo{
		SType:           StructureTypeMemoryAllocateInfo,
		PNext:           (*uintptr)(unsafe.Pointer(&export)),
		AllocationSize:  req.Size,
		MemoryTypeIndex: uint32(bits.TrailingZeros32(req.MemoryTypeBits)),
	}
	var memory DeviceMemory
	if r := c.AllocateMemory(device, &alloc, nil, &memory); r != Success {
		t.Fatalf("vkAllocateMemory: %d", r)
	}
	t.Cleanup(func() { c.FreeMemory(device, memory, nil) })
	if r := c.BindBufferMemory(device, buffer, memory, 0); r != Success {
		t.Fatalf("vkBindBufferMemory: %d", r)
	}
	c.getMemoryFdKHR = GetDeviceProcAddr(device, "vkGetMemoryFdKHR")
	getFd := MemoryGetFdInfoKHR{SType: StructureTypeMemoryGetFdInfoKhr, Memory: memory, HandleType: kind}
	fd := int32(-1)
	if r := c.GetMemoryFdKHR(device, &getFd, &fd); r != Success {
		t.Fatalf("vkGetMemoryFdKHR: %d", r)
	}
	t.Cleanup(func() { syscall.Close(int(fd)) })
	var stat syscall.Stat_t
	if err := syscall.Fstat(int(fd), &stat); err != nil {
		t.Fatalf("vkGetMemoryFdKHR returned invalid descriptor %d: %v", fd, err)
	}
	return fd
}

func TestGetMemoryFdKHR(t *testing.T) {
	c, instance := newTestInstance(t, "VK_KHR_surface")
	pd, device, _ := newTestDevice(t, c, instance, "VK_KHR_external_memory_fd")
	// Opaque FDs are valid exports but cannot be queried for import properties.
	exportBufferFD(t, c, instance, pd, device, ExternalMemoryHandleTypeOpaqueFdBit)
}

func TestGetMemoryFdPropertiesKHR(t *testing.T) {
	c, instance := newTestInstance(t, "VK_KHR_surface")
	pd, device, _ := newTestDevice(t, c, instance, "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf")
	fd := exportBufferFD(t, c, instance, pd, device, ExternalMemoryHandleTypeDmaBufBitExt)
	c.getMemoryFdPropertiesKHR = GetDeviceProcAddr(device, "vkGetMemoryFdPropertiesKHR")
	props := MemoryFdPropertiesKHR{SType: StructureTypeMemoryFdPropertiesKhr}
	if r := c.GetMemoryFdPropertiesKHR(device, ExternalMemoryHandleTypeDmaBufBitExt, fd, &props); r != Success {
		t.Fatalf("vkGetMemoryFdPropertiesKHR(fd %d): %d", fd, r)
	}
	if props.MemoryTypeBits == 0 {
		t.Fatal("vkGetMemoryFdPropertiesKHR reported no memory types for an exported dma-buf")
	}
}

// Exercise the generated call even on import-only drivers and under QEMU.
// Callback addresses live for the lifetime of the process, so reuse the slot.
var fdPropertiesProbe = sync.OnceValue(func() unsafe.Pointer {
	pc := native.NewCallback(func(device Device, kind ExternalMemoryHandleTypeFlagBits, fd int32, out *MemoryFdPropertiesKHR) Result {
		if device != 0x100000001 || kind != ExternalMemoryHandleTypeDmaBufBitExt || out == nil || out.SType != StructureTypeMemoryFdPropertiesKhr {
			return ErrorInitializationFailed
		}
		if fd == -1 {
			return ErrorInvalidExternalHandle
		}
		if fd != 123 {
			return ErrorUnknown
		}
		runtime.GC()
		out.MemoryTypeBits = 0x80000001
		return Success
	})
	return *(*unsafe.Pointer)(unsafe.Pointer(&pc))
})

func TestTrogonNativeFdProperties(t *testing.T) {
	// A driverless test run has no loader to prepare the signatures.
	if SigResultHandleU32I32Ptr.Program == nil {
		if err := InitSignatures(); err != nil {
			t.Fatal(err)
		}
	}
	c := Commands{getMemoryFdPropertiesKHR: fdPropertiesProbe()}
	props := MemoryFdPropertiesKHR{SType: StructureTypeMemoryFdPropertiesKhr}
	if r := c.GetMemoryFdPropertiesKHR(0x100000001, ExternalMemoryHandleTypeDmaBufBitExt, -1, &props); r != ErrorInvalidExternalHandle || props.MemoryTypeBits != 0 {
		t.Fatalf("invalid handle: result %d, bits %#x", r, props.MemoryTypeBits)
	}
	if r := c.GetMemoryFdPropertiesKHR(0x100000001, ExternalMemoryHandleTypeDmaBufBitExt, 123, &props); r != Success || props.MemoryTypeBits != 0x80000001 {
		t.Fatalf("valid handle: result %d, bits %#x", r, props.MemoryTypeBits)
	}
}
