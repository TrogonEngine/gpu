//go:build integration && !(js && wasm)

package wgpu_test

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
	_ "github.com/trogonengine/gpu/internal/hal/allbackends"
)

// forEachRayQueryDevice runs f on the fastest adapter of each native backend
// that has ray queries.
func forEachRayQueryDevice(t *testing.T, f func(*testing.T, *gw.Device)) {
	t.Helper()
	if testing.Short() {
		t.Skip("requires hardware ray queries")
	}
	for _, backend := range []struct {
		name string
		mask gputypes.Backends
		want gputypes.Backend
	}{
		{"Vulkan", gw.BackendsVulkan, gputypes.BackendVulkan},
		{"DX12", gw.BackendsDX12, gputypes.BackendDX12},
		{"Metal", gw.BackendsMetal, gputypes.BackendMetal},
	} {
		t.Run(backend.name, func(t *testing.T) {
			inst, err := gw.CreateInstance(&gw.InstanceDescriptor{Backends: backend.mask})
			if err != nil {
				t.Skip(err)
			}
			defer inst.Release()
			ad, err := inst.RequestAdapter(&gw.RequestAdapterOptions{PowerPreference: gputypes.PowerPreferenceHighPerformance})
			if err != nil {
				t.Skip(err)
			}
			defer ad.Release()
			if ad.Info().Backend != backend.want || !ad.Features().Contains(gputypes.FeatureRayQuery) {
				t.Skip("no ray queries")
			}
			t.Log(ad.Info().Name)
			d, err := ad.RequestDevice(&gw.DeviceDescriptor{
				RequiredFeatures: gputypes.Features(gputypes.FeatureRayQuery),
				RequiredLimits:   gputypes.DefaultLimits().UsingAccelerationStructureValues(ad.Limits()),
			})
			if err != nil {
				t.Fatal(err)
			}
			defer d.Release()
			f(t, d)
		})
	}
}

// Cast four parallel rays against an updated scene and its predecessor.
// The groups must retain independent snapshots after both handles close.
func TestRaySceneBinding(t *testing.T) { forEachRayQueryDevice(t, testRaySceneBinding) }

func testRaySceneBinding(t *testing.T, d *gw.Device) {
	tri := func(z float32) gw.RayGeometry {
		return gw.RayGeometry{Vertices: [][3]float32{{-1, -1, z}, {1, -1, z}, {0, 1, z}}}
	}
	transform := func(x, z float32) [12]float32 { return [12]float32{1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, z} }
	scene, err := d.CreateRayScene([]gw.RayGeometry{tri(0), tri(1)}, []gw.RayInstance{
		{Geometry: 0, Transform: transform(0, 0), CustomData: 7},
		{Geometry: 1, Transform: transform(2, 0), CustomData: 8},
		{Geometry: 0, Transform: transform(4, 2), CustomData: 9},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer scene.Release()
	shader, err := d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: `
enable wgpu_ray_query;
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage,read_write> results: array<vec2<u32>,4>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
 var rq:ray_query;
 let origin=vec3<f32>(2.0*f32(id.x),0.0,-1.0);
 rayQueryInitialize(&rq,scene,RayDesc(0u,255u,0.0,20.0,origin,vec3<f32>(0.0,0.0,1.0)));
 rayQueryProceed(&rq);
 let hit=rayQueryGetCommittedIntersection(&rq);
 results[id.x]=select(vec2<u32>(0u),vec2<u32>(hit.instance_custom_data,bitcast<u32>(hit.t)),hit.kind==1u);
}`})
	if err != nil {
		t.Fatal(err)
	}
	defer shader.Release()
	// Detect a missing scene before a descriptor mismatch reaches the driver.
	empty, err := d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{})
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Release()
	if bad, err := d.CreateComputePipeline(&gw.ComputePipelineDescriptor{Layout: empty, Module: shader, EntryPoint: "main"}); err == nil {
		bad.Release()
		t.Fatal("accepted shader with no acceleration structure layout")
	}
	bgl, err := d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gw.ShaderStageCompute, AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}},
		{Binding: 1, Visibility: gw.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer bgl.Release()
	layout, err := d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{bgl}})
	if err != nil {
		t.Fatal(err)
	}
	defer layout.Release()
	pipeline, err := d.CreateComputePipeline(&gw.ComputePipelineDescriptor{Layout: layout, Module: shader, EntryPoint: "main"})
	if err != nil {
		t.Fatal(err)
	}
	defer pipeline.Release()
	const size = 32
	out, err := d.CreateBuffer(&gw.BufferDescriptor{Size: size, Usage: gw.BufferUsageStorage | gw.BufferUsageCopySrc})
	if err != nil {
		t.Fatal(err)
	}
	defer out.Release()
	stage, err := d.CreateBuffer(&gw.BufferDescriptor{Size: 2 * size, Usage: gw.BufferUsageMapRead | gw.BufferUsageCopyDst})
	if err != nil {
		t.Fatal(err)
	}
	defer stage.Release()
	// No overflow when expanding the supplied range to byte offsets, and
	// no use of an ordinary buffer as an AS input without that usage.
	for _, first := range []uint32{0, 2, ^uint32(0)} {
		geometry := []gw.RayGeometry{{VertexBuffer: stage, FirstVertex: first, VertexCount: 3}}
		if bad, err := d.CreateRayScene(geometry, []gw.RayInstance{{Transform: transform(0, 0)}}); err == nil {
			bad.Release()
			t.Fatalf("accepted invalid ray vertex buffer, first vertex %d", first)
		}
	}
	desc := &gw.BindGroupDescriptor{Layout: bgl, Entries: []gw.BindGroupEntry{
		{Binding: 0, AccelerationStructure: scene}, {Binding: 1, Buffer: out, Size: size},
	}}
	desc.Entries[0].Size = size
	if bad, err := d.CreateBindGroup(desc); err == nil {
		bad.Release()
		t.Fatal("accepted a buffer size for a scene binding")
	}
	desc.Entries[0].Size = 0
	group, err := d.CreateBindGroup(desc)
	if err != nil {
		t.Fatal(err)
	}
	defer group.Release()
	// Refit geometry zero and move the instance of the shared geometry.
	updated, err := d.CreateRaySceneCached([]gw.RayGeometry{tri(3), {}}, []gw.RayInstance{
		{Geometry: 0, Transform: transform(0, 0), CustomData: 7},
		{Geometry: 1, Transform: transform(6, 0), CustomData: 8},
		{Geometry: 0, Transform: transform(4, 2), CustomData: 9},
	}, scene, []uint32{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	defer updated.Release()
	scene.Release()
	if _, err := d.CreateBindGroup(desc); !errors.Is(err, gw.ErrReleased) {
		t.Fatalf("rebind released scene: %v", err)
	}
	desc.Entries[0].AccelerationStructure = updated
	updatedGroup, err := d.CreateBindGroup(desc)
	if err != nil {
		t.Fatal(err)
	}
	defer updatedGroup.Release()
	updated.Release()
	enc, err := d.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, g := range []*gw.BindGroup{updatedGroup, group} {
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatal(err)
		}
		pass.SetPipeline(pipeline)
		pass.SetBindGroup(0, g, nil)
		pass.Dispatch(1, 1, 1)
		if err := pass.End(); err != nil {
			t.Fatal(err)
		}
		enc.CopyBufferToBuffer(out, 0, stage, uint64(i)*size, size)
	}
	cb, err := enc.Finish()
	if err != nil {
		t.Fatal(err)
	}
	defer d.FreeCommandBuffer(cb)
	if _, err = d.Queue().Submit(cb); err != nil {
		t.Fatal(err)
	}
	if err = stage.Map(t.Context(), gw.MapModeRead, 0, 2*size); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := stage.Unmap(); err != nil {
			t.Error(err)
		}
	}()
	data, err := stage.MappedRange(0, 2*size)
	if err != nil {
		t.Fatal(err)
	}
	defer data.Release()
	distances := [...]float32{4, 0, 6, 2, 1, 2, 3, 0}
	for i, want := range []uint32{7, 0, 9, 8, 7, 8, 9, 0} {
		got := binary.LittleEndian.Uint32(data.Bytes()[i*8:])
		distance := math.Float32frombits(binary.LittleEndian.Uint32(data.Bytes()[i*8+4:]))
		if got != want || distance != distances[i] {
			t.Errorf("ray %d hit %d at %v, want %d at %v", i, got, distance, want, distances[i])
		}
	}
}
