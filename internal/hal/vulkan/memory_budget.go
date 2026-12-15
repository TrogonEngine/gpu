//go:build !(js && wasm)

package vulkan

import (
	"unsafe"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// extMemoryBudget reports each heap's budget and use. It only adds a struct
// to a physical-device query, so it need not be enabled on the device.
const extMemoryBudget = "VK_EXT_memory_budget"

var (
	_ hal.MemoryBudgeter = (*Adapter)(nil)
	_ hal.MemoryBudgeter = (*qualifiedAdapter)(nil)
)

// MemoryBudget implements hal.MemoryBudgeter with VK_EXT_memory_budget. The
// driver updates both figures as this and other processes allocate.
func (a *Adapter) MemoryBudget() (budget, usage uint64, ok bool) {
	if a.instance == nil || a.ext == nil || !a.ext.extensions[extMemoryBudget] || a.ext.apiVersion < vkMakeVersion(1, 1, 0) {
		return 0, 0, false
	}
	report := vk.PhysicalDeviceMemoryBudgetPropertiesEXT{SType: vk.StructureTypePhysicalDeviceMemoryBudgetPropertiesExt}
	props := vk.PhysicalDeviceMemoryProperties2{
		SType: vk.StructureTypePhysicalDeviceMemoryProperties2,
		PNext: (*uintptr)(unsafe.Pointer(&report)),
	}
	a.instance.cmds.GetPhysicalDeviceMemoryProperties2(a.physicalDevice, &props)
	return localHeapBudget(&props.MemoryProperties, &report)
}

// MemoryBudget implements hal.MemoryBudgeter for the adapter of a window.
func (a *qualifiedAdapter) MemoryBudget() (budget, usage uint64, ok bool) {
	return a.base.MemoryBudget()
}

// localHeapBudget picks the largest device-local heap: a discrete card also
// lists the small window of its memory that the CPU can write.
func localHeapBudget(props *vk.PhysicalDeviceMemoryProperties, report *vk.PhysicalDeviceMemoryBudgetPropertiesEXT) (budget, usage uint64, ok bool) {
	var size vk.DeviceSize
	for i := range min(int(props.MemoryHeapCount), len(report.HeapBudget)) {
		h := props.MemoryHeaps[i]
		if h.Flags&vk.MemoryHeapFlags(vk.MemoryHeapDeviceLocalBit) == 0 || h.Size <= size || report.HeapBudget[i] == 0 {
			continue
		}
		size = h.Size
		budget, usage, ok = uint64(report.HeapBudget[i]), uint64(report.HeapUsage[i]), true
	}
	return budget, usage, ok
}
