package wgpu

import (
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/nativefeature"
)

// Shader stages of a mesh pipeline, for the visibility of a binding. They need
// FeatureMeshShader.
const (
	ShaderStageTask gputypes.ShaderStages = nativefeature.ShaderStageTask
	ShaderStageMesh gputypes.ShaderStages = nativefeature.ShaderStageMesh
)

// MeshState is the first part of a mesh pipeline. A mesh shader takes the
// place of the vertex stage: it runs in workgroups like a compute shader, and
// each workgroup hands the rasterizer a small mesh.
//
// Such a pipeline has no vertex buffers and no index buffer. It draws with
// RenderPassEncoder.DrawMeshTasks and DrawMeshTasksIndirect, and not in render
// bundles.
type MeshState struct {
	Module     *ShaderModule
	EntryPoint string
	// Constants are the pipeline-overridable constants of the mesh stage, as
	// in VertexState.Constants.
	Constants map[string]float64

	// Task is an optional stage in front of the mesh stage. Each of its
	// workgroups decides how many mesh workgroups follow it, and hands them
	// a payload.
	Task *TaskState

	// ZeroInitializeWorkgroupMemory is
	// ComputePipelineDescriptor.ZeroInitializeWorkgroupMemory for both
	// stages. The mesh a shader writes is workgroup memory too, so a shader
	// that sets everything it outputs is faster with false.
	ZeroInitializeWorkgroupMemory *bool
}

// TaskState describes the task shader stage of a mesh pipeline.
type TaskState struct {
	Module     *ShaderModule
	EntryPoint string
	// Constants are the pipeline-overridable constants of the task stage, as
	// in VertexState.Constants.
	Constants map[string]float64
}

// MeshLimits is what a device with FeatureMeshShader accepts. Pipelines and
// direct draws past it are errors. An indirect draw past it is undefined, so
// the shader that writes its arguments has to keep to it.
type MeshLimits struct {
	// MaxTaskWorkgroups and MaxMeshWorkgroups are the most workgroups of one
	// draw along each axis, and the Total ones the most altogether. The mesh
	// ones hold for a draw without a task stage, and for what each task
	// workgroup starts.
	MaxTaskWorkgroups      [3]uint32
	MaxTaskWorkgroupsTotal uint32
	MaxMeshWorkgroups      [3]uint32
	MaxMeshWorkgroupsTotal uint32
	// The size of a workgroup along each axis, and the invocations in it.
	MaxTaskWorkgroupSize [3]uint32
	MaxTaskInvocations   uint32
	MaxMeshWorkgroupSize [3]uint32
	MaxMeshInvocations   uint32
	// MaxTaskPayloadSize is in bytes.
	MaxTaskPayloadSize uint32
	// The workgroup memory of a stage, in bytes. The mesh that a shader writes
	// is part of it.
	MaxTaskWorkgroupStorageSize uint32
	MaxMeshWorkgroupStorageSize uint32
	// MaxTaskMemorySize and MaxMeshMemorySize bound the workgroup memory of a
	// stage and its task payload together, in bytes.
	MaxTaskMemorySize uint32
	MaxMeshMemorySize uint32
	// MaxMeshVertices and MaxMeshPrimitives bound the arrays of the output.
	MaxMeshVertices   uint32
	MaxMeshPrimitives uint32
	// PreferredTaskInvocations and PreferredMeshInvocations are the workgroup
	// sizes the hardware runs best.
	PreferredTaskInvocations uint32
	PreferredMeshInvocations uint32
}
