// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package mslmap_test

import (
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal/metal/mslmap"
	"github.com/trogonengine/shader/ir"
	"github.com/trogonengine/shader/msl"
)

const wgslTrace = `
enable wgpu_ray_query;
@group(0) @binding(0) var<storage, read_write> hits: array<f32, 4>;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var scene: acceleration_structure;

@compute @workgroup_size(1)
fn main() {
	var query: ray_query;
	rayQueryInitialize(&query, scene, RayDesc(0u, 0xffu, 0.0, 100.0, vec3f(0.0), vec3f(0.0, 0.0, 1.0)));
	while rayQueryProceed(&query) {}
	hits[0] = rayQueryGetCommittedIntersection(&query).t + textureLoad(picture, vec2u(0u), 0).x;
}
`

// TestSceneSlot: a scene takes a slot of the buffer table, the one the
// encoder passes to setAccelerationStructure:atBufferIndex:, and the shader
// looks for it there. macOS 15 and iOS 18 compile it as MSL 3.2.
func TestSceneSlot(t *testing.T) {
	entries := []gputypes.BindGroupLayoutEntry{
		bufferEntry(0, gputypes.ShaderStageCompute, gputypes.BufferBindingTypeStorage),
		{Binding: 1, Visibility: gputypes.ShaderStageCompute, Texture: &gputypes.TextureBindingLayout{}},
		{Binding: 2, Visibility: gputypes.ShaderStageCompute, AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}},
	}
	if slots, _ := mslmap.GroupSlots(entries, gputypes.ShaderStageCompute); slots[2] != 1 {
		t.Fatalf("slots %v, want the scene in buffer slot 1", slots)
	}
	layout := stageLayout(t, gputypes.ShaderStageCompute, entries)
	options := layout.Options(ir.StageCompute, "main")
	options.LangVersion = mslmap.LanguageVersion(mslmap.PlatformMacOS, mslmap.OSVersion{Major: 15})
	out, _, err := msl.Compile(lower(t, wgslTrace), options)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "instance_acceleration_structure scene [[buffer(1)]]") {
		t.Errorf("the scene is not an argument at buffer slot 1:\n%s", out)
	}
}
