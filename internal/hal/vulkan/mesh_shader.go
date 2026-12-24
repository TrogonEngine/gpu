//go:build !(js && wasm)

package vulkan

import (
	"fmt"
	"runtime"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
	"github.com/trogonengine/gpu/internal/indirect"
	"github.com/trogonengine/gpu/internal/nativefeature"
	"github.com/trogonengine/gpu/internal/shaderir"
	"github.com/trogonengine/shader/ir"
	"github.com/trogonengine/shader/spirv"
)

const (
	extMeshShader = "VK_EXT_mesh_shader"

	drawMeshTasksIndirectStride = uint32(indirect.DrawMeshTasksIndirectRecordSize)
)

// queryMeshShader returns the limits of mesh shaders, or nil without them. The
// extension needs SPIR-V 1.4, which Vulkan 1.2 brings.
func (i *Instance) queryMeshShader(device vk.PhysicalDevice, s *extendedFeatureSupport) *hal.MeshLimits {
	if s.apiVersion < vkMakeVersion(1, 2, 0) || !s.extensions[extMeshShader] {
		return nil
	}
	features := vk.PhysicalDeviceMeshShaderFeaturesEXT{SType: vk.StructureTypePhysicalDeviceMeshShaderFeaturesExt}
	features2 := vk.PhysicalDeviceFeatures2{SType: vk.StructureTypePhysicalDeviceFeatures2, PNext: (*uintptr)(unsafe.Pointer(&features))}
	i.cmds.GetPhysicalDeviceFeatures2(device, &features2)
	if features.TaskShader == 0 || features.MeshShader == 0 {
		return nil
	}
	p := vk.PhysicalDeviceMeshShaderPropertiesEXT{SType: vk.StructureTypePhysicalDeviceMeshShaderPropertiesExt}
	p2 := vk.PhysicalDeviceProperties2{SType: vk.StructureTypePhysicalDeviceProperties2, PNext: (*uintptr)(unsafe.Pointer(&p))}
	i.cmds.GetPhysicalDeviceProperties2(device, &p2)
	return &hal.MeshLimits{
		MaxTaskWorkgroups:      p.MaxTaskWorkGroupCount,
		MaxTaskWorkgroupsTotal: p.MaxTaskWorkGroupTotalCount,
		MaxMeshWorkgroups:      p.MaxMeshWorkGroupCount,
		MaxMeshWorkgroupsTotal: p.MaxMeshWorkGroupTotalCount,
		MaxTaskWorkgroupSize:   p.MaxTaskWorkGroupSize,
		MaxTaskInvocations:     p.MaxTaskWorkGroupInvocations,
		MaxMeshWorkgroupSize:   p.MaxMeshWorkGroupSize,
		MaxMeshInvocations:     p.MaxMeshWorkGroupInvocations,
		MaxTaskPayloadSize:     p.MaxTaskPayloadSize,
		// The payload counts against a second limit together with the memory.
		MaxTaskWorkgroupStorageSize: min(p.MaxTaskSharedMemorySize, p.MaxTaskPayloadAndSharedMemorySize-min(p.MaxTaskPayloadSize, p.MaxTaskPayloadAndSharedMemorySize)),
		MaxMeshWorkgroupStorageSize: min(p.MaxMeshSharedMemorySize, p.MaxMeshPayloadAndSharedMemorySize),
		MaxMeshVertices:             p.MaxMeshOutputVertices,
		MaxMeshPrimitives:           p.MaxMeshOutputPrimitives,
		PreferredTaskInvocations:    p.MaxPreferredTaskWorkGroupInvocations,
		PreferredMeshInvocations:    p.MaxPreferredMeshWorkGroupInvocations,
	}
}

// enabledMesh returns the limits when the device is opened with the feature.
func (s *extendedFeatureSupport) enabledMesh(requested gputypes.Features) *hal.MeshLimits {
	if !requested.Contains(nativefeature.MeshShader) {
		return nil
	}
	return s.mesh
}

// taskDispatchLimits is what the translator holds a task shader's dispatch to:
// past the limits the device's behavior is undefined.
func taskDispatchLimits(mesh *hal.MeshLimits) *spirv.TaskDispatchLimits {
	if mesh == nil {
		return nil
	}
	n := mesh.MaxMeshWorkgroups
	return &spirv.TaskDispatchLimits{MaxPerDimension: min(n[0], n[1], n[2]), MaxTotal: mesh.MaxMeshWorkgroupsTotal}
}

// MeshLimits implements hal.MeshDevice.
func (d *Device) MeshLimits() hal.MeshLimits {
	if d.mesh == nil {
		return hal.MeshLimits{}
	}
	return *d.mesh
}

// meshStages compiles the stages of a mesh pipeline that stand in for the
// vertex stage. The names are pinned until the caller unpins; temp holds the
// modules to destroy once the pipeline exists, also with an error.
func (d *Device) meshStages(mesh *hal.MeshState, pinner *runtime.Pinner) (stages []vk.PipelineShaderStageCreateInfo, temp []vk.ShaderModule, err error) {
	if d.mesh == nil {
		return nil, nil, fmt.Errorf("vulkan: the device was opened without mesh shaders")
	}
	add := func(module hal.ShaderModule, stage ir.ShaderStage, bit vk.ShaderStageFlagBits, entryPoint string, constants map[string]float64) error {
		m, ok := module.(*ShaderModule)
		if !ok || m == nil {
			return fmt.Errorf("vulkan: invalid %s shader module", shaderir.StageName(stage))
		}
		handle, own, err := d.compileStage(m, stage, entryPoint, constants, mesh.ZeroInitializeWorkgroupMemory)
		if err != nil {
			return err
		}
		if own {
			temp = append(temp, handle)
		}
		name := append([]byte(entryPoint), 0)
		pinner.Pin(&name[0])
		stages = append(stages, vk.PipelineShaderStageCreateInfo{SType: vk.StructureTypePipelineShaderStageCreateInfo,
			Flags: d.shaderStageFlags, Stage: bit, Module: handle, PName: uintptr(unsafe.Pointer(&name[0]))})
		return nil
	}
	if t := mesh.Task; t != nil {
		if err := add(t.Module, ir.StageTask, vk.ShaderStageTaskBitExt, t.EntryPoint, t.Constants); err != nil {
			return stages, temp, err
		}
	}
	return stages, temp, add(mesh.Module, ir.StageMesh, vk.ShaderStageMeshBitExt, mesh.EntryPoint, mesh.Constants)
}

// DrawMeshTasks implements hal.MeshEncoder.
func (e *RenderPassEncoder) DrawMeshTasks(x, y, z uint32) {
	if e.encoder.active == 0 || e.encoder.device.mesh == nil {
		return
	}
	e.encoder.rec().DrawMeshTasks(e.encoder.active, x, y, z)
}

// DrawMeshTasksIndirect implements hal.MeshEncoder.
func (e *RenderPassEncoder) DrawMeshTasksIndirect(buffer hal.Buffer, offset uint64, drawCount uint32) {
	buf, ok := buffer.(*Buffer)
	if !ok || e.encoder.active == 0 || e.encoder.device.mesh == nil || !indirect.RangeFits(buf.size, offset, indirect.DrawMeshTasksIndirectRecordSize, drawCount) {
		return
	}
	call, batched, ok := indirectCallPlan(e.encoder.device.supportsMultiDrawIndirect,
		e.encoder.device.maxDrawIndirectCount, offset, drawCount, drawMeshTasksIndirectStride)
	if !ok {
		return
	}
	if batched {
		e.encoder.rec().DrawMeshTasksIndirect(e.encoder.active, buf.handle, vk.DeviceSize(call.offset), call.count, call.stride)
		return
	}
	for i := range drawCount {
		at, _ := indirect.RecordOffset(offset, indirect.DrawMeshTasksIndirectRecordSize, i)
		e.encoder.rec().DrawMeshTasksIndirect(e.encoder.active, buf.handle, vk.DeviceSize(at), 1, drawMeshTasksIndirectStride)
	}
}
