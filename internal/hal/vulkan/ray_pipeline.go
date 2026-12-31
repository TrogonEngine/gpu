//go:build !(js && wasm)

package vulkan

import (
	_ "embed"
	"sync"
	"unsafe"

	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

//go:generate glslc --target-env=vulkan1.2 -O rays/closest.rgen -o rays/closest.rgen.spv
//go:generate glslc --target-env=vulkan1.2 -O rays/closest.rmiss -o rays/closest.rmiss.spv
//go:generate glslc --target-env=vulkan1.2 -O rays/closest.rchit -o rays/closest.rchit.spv

//go:embed rays/closest.rgen.spv
var closestGen []byte

//go:embed rays/closest.rmiss.spv
var closestMiss []byte

//go:embed rays/closest.rchit.spv
var closestHit []byte
var closestEntry = [...]byte{'m', 'a', 'i', 'n', 0}

// The immutable pipeline and group handles are shared by all scene snapshots.
// Scene-specific addresses live in the ray generation shader record.
type closestHitPipeline struct {
	once     sync.Once
	err      error
	pipeline vk.Pipeline
	layout   vk.PipelineLayout
	handles  []byte
}

func (p *closestHitPipeline) destroy(d *Device) {
	if p.pipeline != 0 {
		d.cmds.DestroyPipeline(d.handle, p.pipeline, nil)
		p.pipeline = 0
	}
	if p.layout != 0 {
		d.cmds.DestroyPipelineLayout(d.handle, p.layout, nil)
		p.layout = 0
	}
	p.handles = nil
}

func (p *closestHitPipeline) init(d *Device) error {
	layout := vk.PipelineLayoutCreateInfo{SType: vk.StructureTypePipelineLayoutCreateInfo}
	if r := d.cmds.CreatePipelineLayout(d.handle, &layout, nil, &p.layout); r != vk.Success {
		return mapVulkanResult("ray pipeline layout", r)
	}
	var stages [3]vk.PipelineShaderStageCreateInfo
	// Keep modules alive through pipeline creation. If a later module
	// fails, only the successfully initialized stages need cleanup.
	defer func() {
		for _, stage := range stages {
			if stage.Module != 0 {
				d.cmds.DestroyShaderModule(d.handle, stage.Module, nil)
			}
		}
	}()
	var groups [3]vk.RayTracingShaderGroupCreateInfoKHR
	kinds := [3]vk.ShaderStageFlagBits{vk.ShaderStageRaygenBitKhr, vk.ShaderStageMissBitKhr, vk.ShaderStageClosestHitBitKhr}
	const unused = ^uint32(0)
	for i, code := range [3][]byte{closestGen, closestMiss, closestHit} {
		module := vk.ShaderModuleCreateInfo{SType: vk.StructureTypeShaderModuleCreateInfo, CodeSize: uintptr(len(code)), PCode: (*uint32)(unsafe.Pointer(&code[0]))}
		var shader vk.ShaderModule
		if r := d.cmds.CreateShaderModule(d.handle, &module, nil, &shader); r != vk.Success {
			return mapVulkanResult("ray shader module", r)
		}
		stages[i] = vk.PipelineShaderStageCreateInfo{SType: vk.StructureTypePipelineShaderStageCreateInfo, Stage: kinds[i], Module: shader, PName: uintptr(unsafe.Pointer(&closestEntry[0]))}
		groups[i] = vk.RayTracingShaderGroupCreateInfoKHR{SType: vk.StructureTypeRayTracingShaderGroupCreateInfoKhr, Type: vk.RayTracingShaderGroupTypeGeneralKhr, GeneralShader: uint32(i), ClosestHitShader: unused, AnyHitShader: unused, IntersectionShader: unused}
	}
	groups[2].Type = vk.RayTracingShaderGroupTypeTrianglesHitGroupKhr
	groups[2].GeneralShader = unused
	groups[2].ClosestHitShader = 2
	info := vk.RayTracingPipelineCreateInfoKHR{
		SType: vk.StructureTypeRayTracingPipelineCreateInfoKhr, StageCount: 3, PStages: &stages[0], GroupCount: 3, PGroups: &groups[0], MaxPipelineRayRecursionDepth: 1, Layout: p.layout, BasePipelineIndex: -1,
	}
	r := d.cmds.CreateRayPipeline(d.handle, &info, &p.pipeline)
	if r != vk.Success {
		return mapVulkanResult("vkCreateRayTracingPipelinesKHR", r)
	}
	p.handles = make([]byte, 3*d.rayPipeline.ShaderGroupHandleSize)
	if r = d.cmds.RayGroupHandles(d.handle, p.pipeline, 3, p.handles); r != vk.Success {
		return mapVulkanResult("vkGetRayTracingShaderGroupHandlesKHR", r)
	}
	return nil
}
