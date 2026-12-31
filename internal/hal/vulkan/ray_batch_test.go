//go:build !(js && wasm)

package vulkan

import (
	"encoding/binary"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
	"testing"
)

func TestRayTableAlignment(t *testing.T) {
	p := &vk.PhysicalDeviceRayTracingPipelinePropertiesKHR{ShaderGroupHandleSize: 32, ShaderGroupHandleAlignment: 32, ShaderGroupBaseAlignment: 64}
	s := rayStride(p)
	data, handles := make([]byte, s*4), make([]byte, 96)
	for i := range 3 {
		handles[32*i] = byte(i + 1)
	}
	addresses := [3]uint64{16, 32, 1 << 48}
	const base = 0x2010
	tables := fillRayTables(data, handles, base, s, 64, addresses)
	for i, table := range tables[:3] {
		offset := table.DeviceAddress - base
		if table.DeviceAddress%64 != 0 || table.Size != 64 || table.Stride != 64 || data[offset] != byte(i+1) {
			t.Fatalf("table %d: %+v", i, table)
		}
	}
	for i, want := range addresses {
		if got := binary.LittleEndian.Uint64(data[48+32+8*i:]); got != want {
			t.Errorf("address %d: got %x want %x", i, got, want)
		}
	}
	if tables[3] != (vk.StridedDeviceAddressRegionKHR{}) {
		t.Error("unexpected callable group")
	}
}
