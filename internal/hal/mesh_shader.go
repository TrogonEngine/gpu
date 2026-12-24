//go:build !(js && wasm)

package hal

// MeshState describes the stages that replace the vertex stage of a mesh
// pipeline.
type MeshState struct {
	// Module and EntryPoint name the mesh shader.
	Module     ShaderModule
	EntryPoint string

	// Constants are the pipeline-overridable constants of the mesh stage, as
	// in VertexState.Constants.
	Constants map[string]float64

	// Task is the optional task stage.
	Task *TaskState

	// ZeroInitializeWorkgroupMemory is
	// ComputeState.ZeroInitializeWorkgroupMemory for both stages.
	ZeroInitializeWorkgroupMemory bool
}

// TaskState describes the task stage of a mesh pipeline.
type TaskState struct {
	// Module and EntryPoint name the task shader.
	Module     ShaderModule
	EntryPoint string

	// Constants are the pipeline-overridable constants of the task stage.
	Constants map[string]float64
}

// MeshLimits is what a MeshDevice accepts; see the public MeshLimits, whose
// fields these are.
type MeshLimits struct {
	MaxTaskWorkgroups           [3]uint32
	MaxTaskWorkgroupsTotal      uint32
	MaxMeshWorkgroups           [3]uint32
	MaxMeshWorkgroupsTotal      uint32
	MaxTaskWorkgroupSize        [3]uint32
	MaxTaskInvocations          uint32
	MaxMeshWorkgroupSize        [3]uint32
	MaxMeshInvocations          uint32
	MaxTaskPayloadSize          uint32
	MaxTaskWorkgroupStorageSize uint32
	MaxMeshWorkgroupStorageSize uint32
	MaxTaskMemorySize           uint32
	MaxMeshMemorySize           uint32
	MaxMeshVertices             uint32
	MaxMeshPrimitives           uint32
	PreferredTaskInvocations    uint32
	PreferredMeshInvocations    uint32
}

// MeshDevice is a Device opened with nativefeature.MeshShader. Its
// CreateRenderPipeline takes a RenderPipelineDescriptor.Mesh.
type MeshDevice interface {
	MeshLimits() MeshLimits
}

// MeshEncoder is a RenderPassEncoder of a MeshDevice. Core has checked that
// the pipeline is a mesh pipeline, the counts, and the range in the buffer.
type MeshEncoder interface {
	DrawMeshTasks(x, y, z uint32)
	// DrawMeshTasksIndirect does drawCount draws whose arguments, three
	// uint32 each, follow each other in buffer.
	DrawMeshTasksIndirect(buffer Buffer, offset uint64, drawCount uint32)
}
