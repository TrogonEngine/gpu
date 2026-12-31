//go:build !(js && wasm)

package vulkan

import (
	"encoding/binary"
	"errors"
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

var _ hal.RayPipelineDevice = (*Device)(nil)

func (d *Device) SupportsRayPipeline() bool {
	p := d.rayPipeline
	return p != nil && p.MaxRayRecursionDepth >= 1 && p.ShaderGroupHandleSize > 0 && p.ShaderGroupHandleAlignment > 0 && p.ShaderGroupBaseAlignment > 0 && rayStride(p) <= uint64(p.MaxShaderGroupStride)
}

// One record per table, including space for the raygen record's three
// 64-bit addresses. Both alignments are powers of two.
func rayStride(p *vk.PhysicalDeviceRayTracingPipelinePropertiesKHR) uint64 {
	a := uint64(max(p.ShaderGroupHandleAlignment, p.ShaderGroupBaseAlignment))
	return (uint64(p.ShaderGroupHandleSize) + 24 + a - 1) &^ (a - 1)
}

func fillRayTables(data, handles []byte, base, stride, alignment uint64, addresses [3]uint64) (tables [4]vk.StridedDeviceAddressRegionKHR) {
	offset := (-base) & (alignment - 1)
	n := len(handles) / 3
	for i := range 3 {
		rec := data[offset : offset+stride]
		copy(rec, handles[i*n:(i+1)*n])
		if i == 0 {
			for j, address := range addresses {
				binary.LittleEndian.PutUint64(rec[n+j*8:], address)
			}
		}
		tables[i] = vk.StridedDeviceAddressRegionKHR{DeviceAddress: vk.DeviceAddress(base + offset), Stride: vk.DeviceSize(stride), Size: vk.DeviceSize(stride)}
		offset += stride
	}
	return
}

// EncodeRayBatch uses shader-record addresses to avoid modifying descriptor
// layouts shared by ordinary inline query shaders.
func (d *Device) EncodeRayBatch(enc hal.CommandEncoder, b hal.RayBatch) (func(), error) {
	e, ok := enc.(*CommandEncoder)
	if !ok || e.device != d || e.active == 0 || !d.SupportsRayPipeline() || b.Count == 0 || b.Count > d.rayPipeline.MaxRayDispatchInvocationCount {
		return nil, errors.New("vulkan: invalid ray dispatch")
	}
	p := &d.closestHits
	p.once.Do(func() {
		p.err = p.init(d)
		if p.err != nil {
			p.destroy(d)
		}
	})
	if p.err != nil {
		return nil, p.err
	}
	stride := rayStride(d.rayPipeline)
	data := make([]byte, stride*4)
	sbt, err := d.createNativeBuffer(&hal.BufferDescriptor{Size: uint64(len(data)), Usage: gputypes.BufferUsageMapWrite, Label: "ray-shader-table"}, vk.BufferUsageFlags(vk.BufferUsageShaderBindingTableBitKhr|vk.BufferUsageShaderDeviceAddressBit))
	if err != nil {
		return nil, err
	}
	release := func() { d.DestroyBuffer(sbt) }
	addresses := [3]uint64{d.GetAccelerationStructureDeviceAddress(b.Scene), d.getBufferDeviceAddress(b.Rays), d.getBufferDeviceAddress(b.Hits)}
	base := d.getBufferDeviceAddress(sbt)
	if base == 0 || addresses[0] == 0 || addresses[1] == 0 || addresses[2] == 0 || (addresses[1]|addresses[2])&15 != 0 {
		return release, errors.New("vulkan: invalid ray buffer address")
	}
	tables := fillRayTables(data, p.handles, base, stride, uint64(d.rayPipeline.ShaderGroupBaseAlignment), addresses)
	if err := b.WriteFreshBuffer(sbt, 0, data); err != nil {
		return release, err
	}
	e.flushHeld()
	barrier := func(src, dst vk.PipelineStageFlagBits, write, read vk.AccessFlagBits) {
		m := vk.MemoryBarrier{SType: vk.StructureTypeMemoryBarrier, SrcAccessMask: vk.AccessFlags(write), DstAccessMask: vk.AccessFlags(read)}
		vkCmdPipelineBarrier(d.cmds, e.active, vk.PipelineStageFlags(src), vk.PipelineStageFlags(dst), 0, 1, &m, 0, nil, 0, nil)
	}
	barrier(vk.PipelineStageAccelerationStructureBuildBitKhr, vk.PipelineStageRayTracingShaderBitKhr, vk.AccessAccelerationStructureWriteBitKhr, vk.AccessAccelerationStructureReadBitKhr)
	d.cmds.CmdBindPipeline(e.active, vk.PipelineBindPointRayTracingKhr, p.pipeline)
	if err := d.cmds.CmdTraceRaysKHR(e.active, &tables, b.Count, 1, 1); err != nil {
		return release, err
	}
	barrier(vk.PipelineStageRayTracingShaderBitKhr, vk.PipelineStageTransferBit, vk.AccessShaderWriteBit, vk.AccessTransferReadBit)
	e.CopyBufferToBuffer(b.Hits, b.Readback, []hal.BufferCopy{{Size: uint64(b.Count) * hal.RayHitBytes}})
	barrier(vk.PipelineStageTransferBit, vk.PipelineStageHostBit, vk.AccessTransferWriteBit, vk.AccessHostReadBit)
	return release, nil
}
