# Experimental Vulkan ray queries

The native `wgpu` package exposes inline ray queries for opaque triangles
on Vulkan. The API extends WebGPU and requires explicit device features.
See [the integration test](../ray_binding_integration_test.go) for a
complete compute shader, dispatch and readback.

## Creating and binding a scene

1. Check the Vulkan adapter for `gputypes.FeatureRayQuery`. Include it in
   `RequiredFeatures` and request the adapter's acceleration structure limits
   with `gputypes.DefaultLimits().UsingAccelerationStructureValues(adapter.Limits())`.
2. Call `device.CreateRayScene(geometry, instances)`. Each `RayGeometry`
   contains triples of object-space vertices. Each `RayInstance` supplies
   the geometry index, a row-major 3×4 transform and up to 24 bits of
   custom data. Instances can share geometry.
3. Add `AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}`
   to the layout entry and `AccelerationStructure: scene` to the matching
   bind group entry. In WGSL declare `enable wgpu_ray_query;` and bind an
   `acceleration_structure` at the same group and binding.
4. Release the scene after creating the bind groups that use it. Each
   group keeps both levels of the acceleration structure alive through
   completion of its GPU work.

Serialize scene creation with queue submissions. The build runs on the
same GPU queue as the following dispatch and does not consume a swapchain
image. Reuse input slices immediately after the call. The build keeps
its own references to source and destination structures and temporary
buffers until its submission completes.

## Updating a scene

Call `device.CreateRaySceneCached(geometry, instances, previous, reuse)`
to derive a new immutable scene. Supply the current instance list and one
entry per geometry. The `reuse` array maps each new slot to a previous
slot, counting from one. Zero requests a fresh build. The geometry
indices in `RayInstance` remain zero-based.

```go
// Two existing meshes. Only the second one has new vertex positions.
next, err := device.CreateRaySceneCached(
    []wgpu.RayGeometry{{}, {Vertices: deformed}},
    instances, previous, []uint32{1, 2},
)
if err != nil {
    return err
}
previous.Release()
previous = next
```

For transform-only updates, leave both vertex slices empty. Shared
geometries require no vertex upload. A changed triangle list with the
same vertex count uses Vulkan update mode. A different count requires
a new BLAS. The TLAS is refitted when the instance count is unchanged.
Updates always write to a distinct destination, so earlier bind groups
remain valid. If submission returns `ErrDeviceLost`, stop using the device.

## GPU-generated vertices

Allocate a buffer with both `gputypes.BufferUsageStorage` and
`gputypes.BufferUsageBlasInput`. Submit the compute pass writing it on
the same device queue before scene creation. Set `RayGeometry.VertexBuffer`,
`FirstVertex` and `VertexCount` instead of supplying `Vertices`. Each
16-byte record starts with three finite object-space floats. The fourth
word is free for shading data. Counts are in vertices and must describe
whole triangles. Multiple geometries can share a single buffer.

The builder synchronizes compute output, retains the buffer through the
build fence and restores storage access. No CPU mapping or wait is needed.
Serialize scene creation with changes to the buffer and its release.
After creation, later submissions on the same queue may overwrite it.

## Backend coverage

| Backend | HAL code | Advertises `FeatureRayQuery` | Has run |
|---------|----------|------------------------------|---------|
| Vulkan | VK_KHR_acceleration_structure + VK_KHR_ray_query calls | Yes when the adapter supports both: the extensions and device feature are enabled at device creation | Yes: HAL smoke test on an Intel Arc GPU under the Khronos validation layer |
| DX12 | DXR Tier 1.1 (ID3D12Device5 / ID3D12GraphicsCommandList4) | No | No |
| Metal | MTLAccelerationStructure (macOS 15+, iOS 18+) | No | No |
| Software | CPU BVH build and ray-triangle intersection | No: see below | BVH build and intersection: unit tests |
| GLES, Noop | none (returns an error) | No | — |

- On Vulkan the HAL enables the ray tracing extensions and the `FeatureRayQuery` device feature when the adapter
  supports them, and the code has run on hardware: a HAL-level smoke test passed on an Intel Arc GPU under the
  Khronos validation layer. On DX12 and Metal no adapter advertises `FeatureRayQuery` in our loop yet, and neither
  path has run on hardware. Work on #369 found that the Vulkan path also needed missing function loading and a
  struct layout fix before it could run; both landed with the HAL-side Vulkan ray query work.
- The software backend builds BVHs on the CPU, but its SPIR-V interpreter does not execute ray query
  instructions, so it does not advertise `FeatureRayQuery`: a shader that uses `ray_query` cannot run there.

## Verification tool

Run `go test -tags integration -count=1 -v -run '^TestVulkanRaySceneBinding$' .`
in the GPU module. A single command buffer traces the refitted and
original scenes after both application handles are released. Each scene
returns three hits and one miss at the expected positions. The test
skips when Vulkan ray queries are unavailable.

`cmd/raytracing-headless/` creates a software HAL device, builds a BLAS from one triangle, and traces rays
against the resulting BVH in Go on the CPU to render a PNG. It shows the HAL build path. It does not run a shader
ray query.

## Sparse placement updates

Use `device.CreateRayScenePatched(geometry, changed, previous, slots)` when
the instance order and geometry assignments are stable. Supply one geometry
descriptor per previous geometry, leaving unchanged descriptors empty.
Each replacement instance corresponds to a strictly increasing slot in
the original instance array. For a refitted BLAS include every instance
that uses it, since the new structure has a different address.

The queue uploads one 64-byte record per changed instance. The GPU copies
the untouched ranges from the previous scene and builds a separate TLAS.
The previous scene remains valid. Each scene retains its packed placement
buffer for the next update. Use `CreateRaySceneCached` when the topology
changes or the entire placement array needs updating.

## Limitations

- Scene geometry and transforms are immutable.
- The public API supports inline queries only. There are no ray tracing pipelines.
- Not in the W3C WebGPU spec.
- The software BVH uses a simple midpoint split (not SAH): meant for tests, not performance.
