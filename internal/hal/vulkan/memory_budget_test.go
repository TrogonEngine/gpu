//go:build !(js && wasm)

package vulkan

import (
	"testing"

	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

func TestLocalHeapBudget(t *testing.T) {
	local := vk.MemoryHeapFlags(vk.MemoryHeapDeviceLocalBit)
	type heap struct {
		size, budget, usage vk.DeviceSize
		flags               vk.MemoryHeapFlags
	}
	for _, tc := range []struct {
		name          string
		heaps         []heap
		budget, usage uint64
		ok            bool
	}{
		{"none", nil, 0, 0, false},
		{"host memory only", []heap{{100, 90, 10, 0}}, 0, 0, false},
		{"card with a CPU window", []heap{{256, 200, 1, local}, {32000, 30000, 5, 0}, {8000, 7000, 900, local}}, 7000, 900, true},
		{"shared memory", []heap{{16000, 384, 120, local}}, 384, 120, true},
		{"no report", []heap{{8000, 0, 0, local}}, 0, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var props vk.PhysicalDeviceMemoryProperties
			var report vk.PhysicalDeviceMemoryBudgetPropertiesEXT
			props.MemoryHeapCount = uint32(len(tc.heaps))
			for i, h := range tc.heaps {
				props.MemoryHeaps[i].Size, props.MemoryHeaps[i].Flags = h.size, h.flags
				report.HeapBudget[i], report.HeapUsage[i] = h.budget, h.usage
			}
			budget, usage, ok := localHeapBudget(&props, &report)
			if budget != tc.budget || usage != tc.usage || ok != tc.ok {
				t.Fatalf("got %d, %d, %t", budget, usage, ok)
			}
		})
	}
}
