# Mesh shaders

With `FeatureMeshShader` a render pipeline can build its triangles in a shader that runs like a compute shader, instead of reading vertices and indices. Each workgroup outputs one small mesh. An optional task stage in front of it decides how many workgroups follow, so a draw can cull whole clusters without writing a list first.

```go
pipeline, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
	Layout: layout,
	Mesh: &wgpu.MeshState{
		Module: module, EntryPoint: "clusters",
		Task: &wgpu.TaskState{Module: module, EntryPoint: "cull"}, // optional
	},
	Fragment: fragment,
})
pass.SetPipeline(pipeline)
pass.DrawMeshTasks(workgroups, 1, 1) // or DrawMeshTasksIndirect
```

The shaders are WGSL with `enable wgpu_mesh_shader;`, in the syntax of naga:

```wgsl
struct Mesh {
	@builtin(vertices) vertices: array<Vertex, 64>,
	@builtin(primitives) primitives: array<Triangle, 124>,
	@builtin(vertex_count) vertex_count: u32,
	@builtin(primitive_count) primitive_count: u32,
}
var<workgroup> mesh: Mesh;

@mesh(mesh) @workgroup_size(32)
fn clusters(@builtin(local_invocation_index) i: u32, @builtin(workgroup_id) id: vec3<u32>) { ... }
```

## Rules

- A binding for these stages has the visibility `ShaderStageTask` or `ShaderStageMesh`.
- A mesh pipeline has no vertex or index buffers, does not go into render bundles, and does not mix with the other draw calls.
- `Device.MeshLimits` has the limits. Pipelines and direct draws past them are errors. The counts of an indirect draw are read by the hardware as they are: the shader that writes them has to stay within the limits.
- What a task shader asks for is checked in the shader. A dispatch past the limits draws nothing.
- Counts past the size of the output arrays are cut, and an index past the vertices is moved to the last one.

## Speed

The shader writes its mesh to workgroup memory, and the translator adds the copy to the real outputs at the end. So the workgroup memory costs time twice: set `MeshState.ZeroInitializeWorkgroupMemory` to false when the shader writes everything it counts, and keep the output arrays no larger than needed. `MeshLimits.PreferredMeshInvocations` is the workgroup size the hardware runs best.

## Backends

Only Vulkan offers the feature. It needs Vulkan 1.2 and `VK_EXT_mesh_shader` with both stages. The translator writes these stages for SPIR-V only.
