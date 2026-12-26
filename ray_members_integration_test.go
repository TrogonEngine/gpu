//go:build integration && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
)

// rayMembersShader writes every member of a committed intersection. Ray 0
// hits the front of a rotated, scaled and moved triangle, ray 1 its back, and
// ray 2 nothing. The query is made in a helper that takes the scene as an
// argument, and is used again in a loop.
const rayMembersShader = `
enable wgpu_ray_query;
struct Hit {
  t: f32, bary: vec2<f32>, front: f32,
  kind: f32, custom: f32, instance: f32, geometry: f32,
  primitive: f32,
  world: vec4<f32>, object: vec4<f32>,
}
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> hits: array<Hit, 3>;

fn shoot(s: acceleration_structure, o: vec3<f32>, d: vec3<f32>) -> RayIntersection {
  var q: ray_query;
  rayQueryInitialize(&q, s, RayDesc(0u, 255u, 0.0, 100.0, o, d));
  while (rayQueryProceed(&q)) {}
  return rayQueryGetCommittedIntersection(&q);
}

@compute @workgroup_size(1)
fn main() {
  let from = array(vec3(5.5, 7.25, -10.0), vec3(5.5, 7.25, 30.0), vec3(-50.0, 0.0, -10.0));
  let along = array(vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, -1.0), vec3(0.0, 0.0, 1.0));
  for (var i = 0; i < 3; i++) {
    let r = shoot(scene, from[i], along[i]);
    let p = from[i] + along[i] * r.t;
    let local = r.world_to_object * vec4(p, 1.0);
    hits[i] = Hit(r.t, r.barycentrics, f32(r.front_face), f32(r.kind), f32(r.instance_custom_data),
      f32(r.instance_index), f32(r.geometry_index), f32(r.primitive_index),
      vec4(r.object_to_world * vec4(1.0, 2.0, 3.0, 1.0), 0.0), vec4(local, 0.0));
  }
}`

func TestRayIntersectionMembers(t *testing.T) { forEachRayQueryDevice(t, testRayIntersectionMembers) }

func testRayIntersectionMembers(t *testing.T, d *gw.Device) {
	far := [3]float32{900, 900, 900}
	// The second triangle of the second geometry, turned a quarter around z,
	// doubled in x and moved: object (x, y, z) is world (5-y, 6+2x, 7+z).
	scene, err := d.CreateRayScene([]gw.RayGeometry{
		{Vertices: [][3]float32{far, {901, 900, 900}, {900, 901, 900}}},
		{Vertices: [][3]float32{far, {901, 900, 900}, {900, 901, 900}, {0, -1, 0}, {0, 1, 0}, {2, -1, 0}}},
	}, []gw.RayInstance{
		{Geometry: 0, Transform: [12]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, CustomData: 3},
		{Geometry: 1, Transform: [12]float32{0, -1, 0, 5, 2, 0, 0, 6, 0, 0, 1, 7}, CustomData: 1<<24 - 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer scene.Release()

	const size = 3 * 80
	got := traceMembers(t, d, scene, size)
	// World (5.5, 7.25, 7) is object (0.625, -0.5, 0): a quarter of the way
	// from the first corner to the second, and 0.3125 to the third.
	const custom = 1<<24 - 2
	check := func(ray int, name string, offset int, want ...float32) {
		t.Helper()
		for i, w := range want {
			g := math.Float32frombits(binary.LittleEndian.Uint32(got[ray*size/3+offset+4*i:]))
			if math.Abs(float64(g-w)) > 1e-4 {
				t.Errorf("ray %d: %s[%d] = %v, want %v", ray, name, i, g, w)
			}
		}
	}
	for ray, distance := range []float32{17, 23} {
		check(ray, "t", 0, distance)
		check(ray, "barycentrics", 8, 0.25, 0.3125)
		check(ray, "kind", 20, 1)
		check(ray, "custom data", 24, custom)
		check(ray, "instance", 28, 1)
		check(ray, "geometry", 32, 0)
		check(ray, "primitive", 36, 1)
		check(ray, "object to world", 48, 3, 8, 10)
		check(ray, "world to object", 64, 0.625, -0.5, 0)
	}
	front := func(ray int) float32 {
		return math.Float32frombits(binary.LittleEndian.Uint32(got[ray*size/3+16:]))
	}
	// The front is the side from which the corners run clockwise in object
	// space, with x to the right, y up and z away (DirectX Raytracing
	// specification, "Instance flags"). Ray 0 sees them so.
	if front(0) != 1 || front(1) != 0 {
		t.Errorf("front faces: %v and %v, want 1 and 0", front(0), front(1))
	}
	for i := 0; i < size/3; i += 4 {
		// A miss has no members: all of them are zero.
		if v := binary.LittleEndian.Uint32(got[2*size/3+i:]); v != 0 {
			t.Errorf("miss: word %d is %#x, want 0", i/4, v)
		}
	}
}

// traceMembers runs rayMembersShader over a scene and reads its hits back.
func traceMembers(t *testing.T, d *gw.Device, scene *gw.RayScene, size uint64) []byte {
	t.Helper()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	shader, err := d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: rayMembersShader})
	must(err)
	defer shader.Release()
	bgl, err := d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gw.ShaderStageCompute, AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}},
		{Binding: 1, Visibility: gw.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
	}})
	must(err)
	defer bgl.Release()
	layout, err := d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{bgl}})
	must(err)
	defer layout.Release()
	pipeline, err := d.CreateComputePipeline(&gw.ComputePipelineDescriptor{Layout: layout, Module: shader, EntryPoint: "main"})
	must(err)
	defer pipeline.Release()
	out, err := d.CreateBuffer(&gw.BufferDescriptor{Size: size, Usage: gw.BufferUsageStorage | gw.BufferUsageCopySrc})
	must(err)
	defer out.Release()
	stage, err := d.CreateBuffer(&gw.BufferDescriptor{Size: size, Usage: gw.BufferUsageMapRead | gw.BufferUsageCopyDst})
	must(err)
	defer stage.Release()
	group, err := d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: bgl, Entries: []gw.BindGroupEntry{
		{Binding: 0, AccelerationStructure: scene}, {Binding: 1, Buffer: out, Size: size},
	}})
	must(err)
	defer group.Release()
	enc, err := d.CreateCommandEncoder(nil)
	must(err)
	pass, err := enc.BeginComputePass(nil)
	must(err)
	pass.SetPipeline(pipeline)
	pass.SetBindGroup(0, group, nil)
	pass.Dispatch(1, 1, 1)
	must(pass.End())
	enc.CopyBufferToBuffer(out, 0, stage, 0, size)
	cb, err := enc.Finish()
	must(err)
	defer d.FreeCommandBuffer(cb)
	_, err = d.Queue().Submit(cb)
	must(err)
	must(stage.Map(t.Context(), gw.MapModeRead, 0, size))
	defer func() { must(stage.Unmap()) }()
	data, err := stage.MappedRange(0, size)
	must(err)
	defer data.Release()
	return append([]byte(nil), data.Bytes()...)
}
