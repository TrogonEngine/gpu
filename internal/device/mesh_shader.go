//go:build !(js && wasm)

package device

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/nativefeature"
	"github.com/trogonengine/gpu/internal/resource"
	"github.com/trogonengine/shader/ir"
)

// MeshLimits returns the limits of mesh pipelines.
func (d *Device) MeshLimits() hal.MeshLimits {
	d = orZero(d)
	if d.core == nil || d.released.Load() {
		return hal.MeshLimits{}
	}
	return d.core.MeshLimits()
}

// validateMeshStages applies the pipeline constants of the stages of a mesh
// pipeline, and checks them against the device and against each other.
func (d *Device) validateMeshStages(halDesc *hal.RenderPipelineDescriptor, extras RenderPipelineExtras) error {
	limits := d.core.MeshLimits()
	check := func(module *resource.ShaderModule, stage ir.ShaderStage, bit gputypes.ShaderStages, entryPoint string, constants map[string]float64) (payload uint32, known bool, err error) {
		mod, info, index, err := module.SpecializedEntryPoint(stage, entryPoint, constants)
		if err != nil || index < 0 {
			return 0, false, err
		}
		if payload, err = core.ValidateMeshShader(mod, &mod.EntryPoints[index], limits); err != nil {
			return 0, false, err
		}
		if err := validatePushConstantShader(mod, info, index, extras.Layout, bit); err != nil {
			return 0, false, err
		}
		return payload, true, validateRayShader(mod, info, index, extras.Layout, bit)
	}
	fail := func(stage string, err error) error {
		return fmt.Errorf("wgpu: CreateRenderPipeline %q: %s stage: %w", halDesc.Label, stage, err)
	}
	mesh := halDesc.Mesh
	reads, knownMesh, err := check(extras.MeshModule, ir.StageMesh, nativefeature.ShaderStageMesh, mesh.EntryPoint, mesh.Constants)
	if err != nil {
		return fail("mesh", err)
	}
	writes, knownTask := uint32(0), true
	if mesh.Task != nil {
		if writes, knownTask, err = check(extras.TaskModule, ir.StageTask, nativefeature.ShaderStageTask, mesh.Task.EntryPoint, mesh.Task.Constants); err != nil {
			return fail("task", err)
		}
	}
	if knownMesh && knownTask && reads != writes {
		return fail("mesh", fmt.Errorf("it reads a task payload of %d bytes, and the task stage writes %d", reads, writes))
	}
	return nil
}

// geometryBindingSizes returns the binding sizes of the vertex stage, or of the
// stages that replace it.
func geometryBindingSizes(halDesc *hal.RenderPipelineDescriptor, extras RenderPipelineExtras) map[ir.ResourceBinding]uint64 {
	if halDesc.Mesh == nil {
		return extras.VertexModule.BindingSizes(ir.StageVertex, halDesc.Vertex.EntryPoint)
	}
	sizes := extras.MeshModule.BindingSizes(ir.StageMesh, halDesc.Mesh.EntryPoint)
	if halDesc.Mesh.Task == nil {
		return sizes
	}
	return mergeShaderBindingSizes(sizes, extras.TaskModule.BindingSizes(ir.StageTask, halDesc.Mesh.Task.EntryPoint))
}

// meshDraw returns the workgroups a draw with the pipeline may start.
func (d *Device) meshDraw(halDesc *hal.RenderPipelineDescriptor) core.MeshDraw {
	if halDesc.Mesh == nil {
		return core.MeshDraw{}
	}
	limits := d.core.MeshLimits()
	if halDesc.Mesh.Task != nil {
		return core.MeshDraw{PerAxis: limits.MaxTaskWorkgroups, Total: limits.MaxTaskWorkgroupsTotal}
	}
	return core.MeshDraw{PerAxis: limits.MaxMeshWorkgroups, Total: limits.MaxMeshWorkgroupsTotal}
}
