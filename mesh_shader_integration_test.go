//go:build integration && !(js && wasm)

package wgpu_test

import (
	"encoding/binary"
	"errors"
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
	"github.com/trogonengine/gpu/internal/core"
)

// The picture is 8x8 cells of 8x8 pixels. One mesh workgroup draws a row of
// cells as eight quads, and gives each its color per primitive.
const meshWGSL = `
enable wgpu_mesh_shader;
struct Payload { rows: array<u32, 8>, }
struct V { @builtin(position) at: vec4<f32>, @location(0) row: f32, }
struct P {
	@builtin(triangle_indices) indices: vec3<u32>,
	@builtin(cull_primitive) cull: bool,
	@per_primitive @location(1) @interpolate(flat) cell: u32,
}
struct Out {
	@builtin(vertices) vertices: array<V, 32>,
	@builtin(primitives) primitives: array<P, 16>,
	@builtin(vertex_count) vertex_count: u32,
	@builtin(primitive_count) primitive_count: u32,
}
var<task_payload> payload: Payload;
var<workgroup> out: Out;
var<workgroup> kept: atomic<u32>;
override cells: u32 = 8u;
@group(0) @binding(0) var<storage, read> keep: array<u32>;

fn quads(index: u32, row: u32) {
	out.vertex_count = cells * 4u;
	out.primitive_count = cells * 2u;
	if index >= cells { return; }
	let first = index * 4u;
	for (var i = 0u; i < 4u; i++) {
		let corner = vec2(f32(index + (i & 1u)), f32(row + (i >> 1u)));
		out.vertices[first + i] = V(vec4(corner.x / 4.0 - 1.0, 1.0 - corner.y / 4.0, 0.5, 1.0), f32(row));
	}
	// The second cell of each row is cut out by its primitives.
	out.primitives[index * 2u] = P(vec3(first, first + 1u, first + 2u), index == 1u, index);
	out.primitives[index * 2u + 1u] = P(vec3(first + 2u, first + 1u, first + 3u), index == 1u, index);
}

@task @payload(payload) @workgroup_size(8)
fn pick(@builtin(local_invocation_index) index: u32) -> @builtin(mesh_task_size) vec3<u32> {
	if keep[index] != 0u { payload.rows[atomicAdd(&kept, 1u)] = index; }
	workgroupBarrier();
	return vec3(atomicLoad(&kept), 1u, 1u);
}
@mesh(out) @payload(payload) @workgroup_size(8)
fn picked(@builtin(local_invocation_index) index: u32, @builtin(workgroup_id) group: vec3<u32>) {
	quads(index, payload.rows[group.x]);
}
@mesh(out) @workgroup_size(8)
fn all(@builtin(local_invocation_index) index: u32, @builtin(workgroup_id) group: vec3<u32>) {
	quads(index, group.x + group.y * 4u);
}
@mesh(out) @workgroup_size(256)
fn huge(@builtin(local_invocation_index) index: u32) { quads(index, 0u); }

@fragment fn fs(@location(0) row: f32, p: Cell) -> @location(0) vec4<f32> {
	return vec4(f32(p.cell) / 255.0, floor(row + 0.5) / 255.0, 1.0, 1.0);
}
struct Cell { @per_primitive @location(1) @interpolate(flat) cell: u32, }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4(f32(i), 0.0, 0.0, 1.0); }
@fragment fn plain() -> @location(0) vec4<f32> { return vec4(1.0); }`

func TestVulkanMeshShader(t *testing.T) {
	d := openVulkan(t, gw.FeatureMeshShader)
	limits := d.MeshLimits()
	t.Logf("%+v", limits)
	const size, cell = 64, 8
	module := must(d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: meshWGSL}))(t)
	bgl := must(d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gw.ShaderStageTask, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeReadOnlyStorage}}}}))(t)
	layout := must(d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{bgl}}))(t)
	keep := must(d.CreateBuffer(&gw.BufferDescriptor{Size: 32, Usage: gw.BufferUsageStorage | gw.BufferUsageCopyDst}))(t)
	args := must(d.CreateBuffer(&gw.BufferDescriptor{Size: 28, Usage: gw.BufferUsageIndirect | gw.BufferUsageCopyDst}))(t)
	group := must(d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: bgl, Entries: []gw.BindGroupEntry{{Binding: 0, Buffer: keep, Size: 32}}}))(t)
	texture := func(format gputypes.TextureFormat) (*gw.Texture, *gw.TextureView) {
		x := must(d.CreateTexture(&gw.TextureDescriptor{Size: gw.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
			Dimension: gw.TextureDimension2D, Format: format, Usage: gw.TextureUsageCopySrc | gw.TextureUsageRenderAttachment}))(t)
		return x, must(d.CreateTextureView(x, nil))(t)
	}
	target, view := texture(gw.TextureFormatRGBA8Unorm)
	_, depth := texture(gw.TextureFormatDepth32Float)
	describe := func(mesh *gw.MeshState) *gw.RenderPipelineDescriptor {
		return &gw.RenderPipelineDescriptor{Layout: layout, Mesh: mesh,
			Fragment:     &gw.FragmentState{Module: module, EntryPoint: "fs", Targets: []gputypes.ColorTargetState{{Format: gw.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
			DepthStencil: &gw.DepthStencilState{Format: gw.TextureFormatDepth32Float, DepthWriteEnabled: true, DepthCompare: gputypes.CompareFunctionLess},
			Multisample:  gputypes.MultisampleState{Count: 1, Mask: ^uint64(0)}}
	}
	unset := false
	all := must(d.CreateRenderPipeline(describe(&gw.MeshState{Module: module, EntryPoint: "all"})))(t)
	six := must(d.CreateRenderPipeline(describe(&gw.MeshState{Module: module, EntryPoint: "all", Constants: map[string]float64{"cells": 6}, ZeroInitializeWorkgroupMemory: &unset})))(t)
	task := must(d.CreateRenderPipeline(describe(&gw.MeshState{Module: module, EntryPoint: "picked", Task: &gw.TaskState{Module: module, EntryPoint: "pick"}})))(t)

	draw := func(p *gw.RenderPipeline, do func(*gw.RenderPassEncoder)) error {
		e, err := d.CreateCommandEncoder(nil)
		if err != nil {
			return err
		}
		x, err := e.BeginRenderPass(&gw.RenderPassDescriptor{ColorAttachments: []gw.RenderPassColorAttachment{{View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}},
			DepthStencilAttachment: &gw.RenderPassDepthStencilAttachment{View: depth, DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1}})
		if err != nil {
			return err
		}
		if p != nil {
			x.SetPipeline(p)
		}
		x.SetBindGroup(0, group, nil)
		do(x)
		if err := x.End(); err != nil {
			return err
		}
		commands, err := e.Finish()
		if err != nil {
			return err
		}
		_, err = d.Queue().Submit(commands)
		return err
	}
	check := func(name string, p *gw.RenderPipeline, want func(col, row int) bool, do func(*gw.RenderPassEncoder)) {
		t.Helper()
		if err := draw(p, do); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		pix := readTexture(t, d, target, size, size)
		for y := range size {
			for x := range size {
				col, row, expect := x/cell, y/cell, uint32(0)
				if col != 1 && want(col, row) {
					expect = 0xffff0000 | uint32(row)<<8 | uint32(col)
				}
				if got := pix[y*size+x]; got != expect {
					t.Fatalf("%s: pixel %d,%d is %#x, want %#x", name, x, y, got, expect)
				}
			}
		}
	}
	words := func(b *gw.Buffer, v ...uint32) {
		data := make([]byte, 0, 32)
		for _, w := range v {
			data = binary.LittleEndian.AppendUint32(data, w)
		}
		if err := d.Queue().WriteBuffer(b, 0, data); err != nil {
			t.Fatal(err)
		}
	}
	check("direct", all, func(_, row int) bool { return true }, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(4, 2, 1) })
	check("constants", six, func(col, row int) bool { return col < 6 && row < 3 }, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(3, 1, 1) })
	// Without overrides nothing but the mesh stage asks for a module per stage.
	fixed := must(d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: strings.Replace(meshWGSL, "override cells: u32", "const cells", 1)}))(t)
	one := describe(&gw.MeshState{Module: fixed, EntryPoint: "all"})
	one.Fragment.Module = fixed
	check("one module", must(d.CreateRenderPipeline(one))(t), func(_, row int) bool { return row < 2 }, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(2, 1, 1) })
	check("none", all, func(_, _ int) bool { return false }, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(0, 1, 1) })
	words(args, 9, 5, 1, 1, 0, 0, 0)
	check("indirect", all, func(_, row int) bool { return row < 5 }, func(x *gw.RenderPassEncoder) { x.DrawMeshTasksIndirect(args, 4) })
	words(keep, 0, 1, 1, 0, 0, 1, 0, 1)
	words(args, 1, 1, 1, 1, 1, 1, 0)
	kept := func(_, row int) bool { return row == 1 || row == 2 || row == 5 || row == 7 }
	check("task", task, kept, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(1, 1, 1) })
	check("task indirect", task, kept, func(x *gw.RenderPassEncoder) { x.DrawMeshTasksIndirect(args, 0) })

	// What the device must refuse.
	vertex := describe(nil)
	vertex.Vertex = gw.VertexState{Module: module, EntryPoint: "vs"}
	vertex.Fragment.EntryPoint = "plain"
	old := must(d.CreateRenderPipeline(vertex))(t)
	for name, c := range map[string]struct {
		p    *gw.RenderPipeline
		do   func(*gw.RenderPassEncoder)
		want string
	}{
		"draw":        {all, func(x *gw.RenderPassEncoder) { x.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1}) }, "a mesh pipeline draws with DrawMeshTasks"},
		"tasks":       {old, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(1, 1, 1) }, "no mesh stage"},
		"count":       {all, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(limits.MaxMeshWorkgroups[0]+1, 1, 1) }, "the most along each axis"},
		"total":       {all, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(65535, 65535, 1) }, "the most altogether"},
		"usage":       {all, func(x *gw.RenderPassEncoder) { x.DrawMeshTasksIndirect(keep, 0) }, "BufferUsageIndirect"},
		"alignment":   {all, func(x *gw.RenderPassEncoder) { x.DrawMeshTasksIndirect(args, 2) }, "not 4-byte aligned"},
		"range":       {all, func(x *gw.RenderPassEncoder) { x.DrawMeshTasksIndirect(args, 20) }, "exceeds buffer size"},
		"indirect":    {old, func(x *gw.RenderPassEncoder) { x.DrawMeshTasksIndirect(args, 0) }, "no mesh stage"},
		"no pipeline": {nil, func(x *gw.RenderPassEncoder) { x.DrawMeshTasks(1, 1, 1) }, "pipeline"},
	} {
		if err := draw(c.p, c.do); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want an error with %q", name, err, c.want)
		}
	}
	for name, c := range map[string]struct {
		change func(*gw.RenderPipelineDescriptor)
		want   string
	}{
		"both stages": {func(p *gw.RenderPipelineDescriptor) { p.Vertex = vertex.Vertex }, "no vertex stage"},
		"no module":   {func(p *gw.RenderPipelineDescriptor) { p.Mesh = &gw.MeshState{EntryPoint: "all"} }, "needs a module"},
		"huge":        {func(p *gw.RenderPipelineDescriptor) { p.Mesh.EntryPoint = "huge" }, "workgroup"},
		"payload":     {func(p *gw.RenderPipelineDescriptor) { p.Mesh.EntryPoint = "picked" }, "task payload of 32 bytes"},
		"wrong stage": {func(p *gw.RenderPipelineDescriptor) { p.Mesh.EntryPoint = "vs" }, "vs"},
	} {
		p := describe(&gw.MeshState{Module: module, EntryPoint: "all"})
		c.change(p)
		if _, err := d.CreateRenderPipeline(p); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want an error with %q", name, err, c.want)
		}
	}
	bundle, err := d.CreateRenderBundleEncoder(&gw.RenderBundleEncoderDescriptor{ColorFormats: []gputypes.TextureFormat{gw.TextureFormatRGBA8Unorm},
		DepthStencilFormat: gw.TextureFormatDepth32Float, SampleCount: 1})
	if err != nil {
		t.Fatal(err)
	}
	bundle.SetPipeline(all)
	if _, err := bundle.Finish(nil); err == nil || !strings.Contains(err.Error(), "DrawMeshTasks") {
		t.Errorf("a bundle took a mesh pipeline: %v", err)
	}
}

func TestVulkanMeshShaderNeedsFeature(t *testing.T) {
	d := openVulkan(t)
	if d.MeshLimits() != (gw.MeshLimits{}) {
		t.Error("limits without the feature")
	}
	var missing *core.FeatureError
	if _, err := d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: meshWGSL}); !errors.As(err, &missing) {
		t.Errorf("the shader: %v", err)
	}
	if _, err := d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Visibility: gw.ShaderStageMesh, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform}}}}); !errors.As(err, &missing) {
		t.Errorf("the layout: %v", err)
	}
	if _, err := d.CreateRenderPipeline(&gw.RenderPipelineDescriptor{Mesh: &gw.MeshState{EntryPoint: "all"}}); !errors.As(err, &missing) {
		t.Errorf("the pipeline: %v", err)
	}
}
