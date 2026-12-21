// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm)

package allbackends_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
)

// Push constants (FeaturePushConstants, native only): the shaders read
// var<immediate>, which naga writes as Vulkan push constants, D3D12 root
// constants or a Metal buffer argument. These tests run on every backend that
// offers the feature; GLES and the software backend do not.

// pushConstantColorShader draws a full-height quad over [pc.xs.x, pc.xs.y]
// in NDC x in the color pc.color: the vertex stage reads bytes [16, 32), the
// fragment stage bytes [0, 16).
const pushConstantColorShader = `
struct PC { color: vec4<f32>, xs: vec4<f32> }
var<immediate> pc: PC;

@vertex
fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = quad[v % 6u];
    return vec4<f32>(select(pc.xs.x, pc.xs.y, c.x > 0.0), c.y, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return pc.color;
}
`

// pushConstantComputeShader writes a * b + c of its push constants.
const pushConstantComputeShader = `
struct PC { a: u32, b: u32, c: u32 }
var<immediate> pc: PC;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn main() {
    out[0] = pc.a * pc.b + pc.c;
}
`

// forEachPushConstantDevice runs fn on a device with FeaturePushConstants
// and 64 bytes of push constants, on every backend whose adapter offers it.
func forEachPushConstantDevice(t *testing.T, fn func(t *testing.T, device *wgpu.Device)) {
	t.Helper()
	for _, b := range overrideBackends {
		t.Run(string(b.name), func(t *testing.T) {
			if b.dxil {
				t.Setenv("GOGPU_DX12_DXIL", "1")
			} else {
				t.Setenv("GOGPU_DX12_DXIL", "0")
			}
			var flags gputypes.InstanceFlags
			var vvl *vvlCapture
			if b.backend == gputypes.BackendVulkan && !b.software {
				flags, vvl = startVulkanValidation(t)
			}
			instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: b.backends, Flags: flags})
			if err != nil {
				t.Skipf("CreateInstance: %v", err)
			}
			t.Cleanup(instance.Release)
			adapter, err := instance.RequestAdapter(&wgpu.RequestAdapterOptions{
				PowerPreference: gputypes.PowerPreferenceLowPower, ForceFallbackAdapter: b.software,
			})
			if err != nil {
				t.Skipf("no adapter: %v", err)
			}
			t.Cleanup(adapter.Release)
			info := adapter.Info()
			if !isOverrideTarget(b, info) {
				t.Skipf("no %s adapter (got %s, backend %v)", b.name, info.Name, info.Backend)
			}
			if !adapter.Features().Contains(gputypes.FeaturePushConstants) {
				t.Skipf("%s does not offer PushConstants", info.Name)
			}
			limits := gputypes.DefaultLimits()
			limits.MaxPushConstantSize = 64
			device, err := adapter.RequestDevice(&wgpu.DeviceDescriptor{
				Label:            "push-constants",
				RequiredFeatures: gputypes.Features(gputypes.FeaturePushConstants),
				RequiredLimits:   limits,
			})
			if err != nil {
				t.Fatalf("RequestDevice with PushConstants on %s: %v", info.Name, err)
			}
			t.Cleanup(device.Release)
			if vvl != nil {
				requireLayerActive(t, vvl)
			}
			t.Logf("adapter: %s (%v)", info.Name, info.Backend)
			fn(t, device)
		})
	}
}

func newPushConstantLayout(t *testing.T, device *wgpu.Device, bgls []*wgpu.BindGroupLayout, ranges ...gputypes.PushConstantRange) *wgpu.PipelineLayout {
	t.Helper()
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label: "push-constants", BindGroupLayouts: bgls, PushConstantRanges: ranges,
	})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	t.Cleanup(layout.Release)
	return layout
}

// pushColor returns the 32 push constant bytes of pushConstantColorShader.
func pushColor(rgba [4]uint32, xLo, xHi float32) []byte {
	words := make([]uint32, 8)
	for i, c := range rgba {
		words[i] = math.Float32bits(float32(c) / 255)
	}
	words[4], words[5] = math.Float32bits(xLo), math.Float32bits(xHi)
	data := make([]byte, 32)
	putWords(data, words)
	return data
}

// TestPushConstantsRender draws the left half and the right half of the
// target with one pipeline whose vertex and fragment stages read different
// push constant ranges: once in the pass, and once more from a bundle, so
// each half gets its color twice.
func TestPushConstantsRender(t *testing.T) {
	forEachPushConstantDevice(t, func(t *testing.T, device *wgpu.Device) {
		layout := newPushConstantLayout(t, device, nil,
			gputypes.PushConstantRange{Stages: wgpu.ShaderStageFragment, Start: 0, End: 16},
			gputypes.PushConstantRange{Stages: wgpu.ShaderStageVertex, Start: 16, End: 32},
		)
		shader := newDynamicShader(t, device, pushConstantColorShader)
		add := gputypes.BlendComponent{
			SrcFactor: gputypes.BlendFactorOne, DstFactor: gputypes.BlendFactorOne, Operation: gputypes.BlendOperationAdd,
		}
		pipeline, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
			Label:  "push-constants",
			Layout: layout,
			Vertex: wgpu.VertexState{Module: shader, EntryPoint: "vs"},
			Fragment: &wgpu.FragmentState{
				Module: shader, EntryPoint: "fs",
				Targets: []gputypes.ColorTargetState{{
					Format:    gputypes.TextureFormatRGBA8Unorm,
					Blend:     &gputypes.BlendState{Color: add, Alpha: add},
					WriteMask: gputypes.ColorWriteMaskAll,
				}},
			},
			Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
			Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
		})
		if err != nil {
			t.Fatalf("CreateRenderPipeline: %v", err)
		}
		t.Cleanup(pipeline.Release)

		draw := func(set func(stages gputypes.ShaderStages, offset uint32, data []byte), rgba [4]uint32, xLo, xHi float32) {
			data := pushColor(rgba, xLo, xHi)
			set(wgpu.ShaderStageFragment, 0, data[:16])
			set(wgpu.ShaderStageVertex, 16, data[16:])
		}
		bundle := recordBundle(t, device, func(enc *wgpu.RenderBundleEncoder) {
			enc.SetPipeline(pipeline)
			draw(enc.SetPushConstants, [4]uint32{10, 0, 0, 10}, -1, 0)
			enc.Draw(gputypes.DrawArgs{VertexCount: 6, InstanceCount: 1})
			draw(enc.SetPushConstants, [4]uint32{0, 20, 0, 10}, 0, 1)
			enc.Draw(gputypes.DrawArgs{VertexCount: 6, InstanceCount: 1})
		})
		px := newBundleTarget(t, device, 0).render(t, device, func(pass *wgpu.RenderPassEncoder) {
			pass.SetPipeline(pipeline)
			draw(pass.SetPushConstants, [4]uint32{10, 0, 0, 10}, -1, 0)
			pass.Draw(gputypes.DrawArgs{VertexCount: 6, InstanceCount: 1})
			draw(pass.SetPushConstants, [4]uint32{0, 20, 0, 10}, 0, 1)
			pass.Draw(gputypes.DrawArgs{VertexCount: 6, InstanceCount: 1})
			pass.ExecuteBundles(bundle)
		})
		checkHalves(t, px, [4]uint32{20, 0, 0, 20}, [4]uint32{0, 40, 0, 20})
	})
}

// TestPushConstantsCompute dispatches twice with different push constants,
// the second time indirectly, which runs core's indirect validation pass in
// between: the push constants must survive it.
func TestPushConstantsCompute(t *testing.T) {
	forEachPushConstantDevice(t, func(t *testing.T, device *wgpu.Device) {
		bgl := newBindGroupLayout(t, device, gputypes.BindGroupLayoutEntry{
			Binding: 0, Visibility: wgpu.ShaderStageCompute,
			Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
		})
		layout := newPushConstantLayout(t, device, []*wgpu.BindGroupLayout{bgl},
			gputypes.PushConstantRange{Stages: wgpu.ShaderStageCompute, Start: 0, End: 12})
		pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
			Label: "push-constants", Layout: layout,
			Module: newDynamicShader(t, device, pushConstantComputeShader), EntryPoint: "main",
		})
		if err != nil {
			t.Fatalf("CreateComputePipeline: %v", err)
		}
		t.Cleanup(pipeline.Release)

		out := [2]*wgpu.Buffer{}
		groups := [2]*wgpu.BindGroup{}
		for i := range out {
			out[i] = newPublicBuffer(t, device, 4, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
			groups[i] = newBindGroup(t, device, bgl, wgpu.BindGroupEntry{Binding: 0, Buffer: out[i], Size: 4})
		}
		args := newPublicBuffer(t, device, 12, wgpu.BufferUsageIndirect|wgpu.BufferUsageCopyDst)
		argBytes := make([]byte, 12)
		putWords(argBytes, []uint32{1, 1, 1})
		if err := device.Queue().WriteBuffer(args, 0, argBytes); err != nil {
			t.Fatalf("WriteBuffer: %v", err)
		}

		enc := newEncoder(t, device)
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(pipeline)
		pass.SetPushConstants(0, u32Bytes(6, 7, 1))
		pass.SetBindGroup(0, groups[0], nil)
		pass.Dispatch(1, 1, 1)
		// Only c changes: a and b must still be set after the validation.
		pass.SetPushConstants(8, u32Bytes(100))
		pass.SetBindGroup(0, groups[1], nil)
		pass.DispatchIndirect(args, 0)
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		staging := newPublicBuffer(t, device, 8, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
		enc.CopyBufferToBuffer(out[0], 0, staging, 0, 4)
		enc.CopyBufferToBuffer(out[1], 0, staging, 4, 4)
		submit(t, device, enc)
		got := readPublicBuffer(t, staging, 2)
		if got[0] != 43 || got[1] != 142 {
			t.Fatalf("results = %v, want [43 142]", got)
		}
	})
}

// TestPushConstantsZeroAfterLayoutChange checks that a pipeline whose layout
// differs from the previous one starts with zeroed push constants.
func TestPushConstantsZeroAfterLayoutChange(t *testing.T) {
	forEachPushConstantDevice(t, func(t *testing.T, device *wgpu.Device) {
		bgl := newBindGroupLayout(t, device, gputypes.BindGroupLayoutEntry{
			Binding: 0, Visibility: wgpu.ShaderStageCompute,
			Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
		})
		newPipeline := func() *wgpu.ComputePipeline {
			layout := newPushConstantLayout(t, device, []*wgpu.BindGroupLayout{bgl},
				gputypes.PushConstantRange{Stages: wgpu.ShaderStageCompute, Start: 0, End: 12})
			pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
				Label: "push-constants", Layout: layout,
				Module: newDynamicShader(t, device, pushConstantComputeShader), EntryPoint: "main",
			})
			if err != nil {
				t.Fatalf("CreateComputePipeline: %v", err)
			}
			t.Cleanup(pipeline.Release)
			return pipeline
		}
		first, second := newPipeline(), newPipeline()
		out := newPublicBuffer(t, device, 4, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
		group := newBindGroup(t, device, bgl, wgpu.BindGroupEntry{Binding: 0, Buffer: out, Size: 4})

		enc := newEncoder(t, device)
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(first)
		pass.SetPushConstants(0, u32Bytes(6, 7, 1))
		pass.SetPipeline(second)
		pass.SetPushConstants(4, u32Bytes(9))
		pass.SetBindGroup(0, group, nil)
		pass.Dispatch(1, 1, 1)
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		staging := newPublicBuffer(t, device, 4, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
		enc.CopyBufferToBuffer(out, 0, staging, 0, 4)
		submit(t, device, enc)
		if got := readPublicBuffer(t, staging, 1); got[0] != 0 {
			t.Fatalf("result = %d, want 0 (a and c cleared by the new layout)", got[0])
		}
	})
}

// TestPushConstantsValidationError checks that an upload outside the
// pipeline layout's ranges invalidates the encoder.
func TestPushConstantsValidationError(t *testing.T) {
	forEachPushConstantDevice(t, func(t *testing.T, device *wgpu.Device) {
		bgl := newBindGroupLayout(t, device, gputypes.BindGroupLayoutEntry{
			Binding: 0, Visibility: wgpu.ShaderStageCompute,
			Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
		})
		layout := newPushConstantLayout(t, device, []*wgpu.BindGroupLayout{bgl},
			gputypes.PushConstantRange{Stages: wgpu.ShaderStageCompute, Start: 0, End: 12})
		pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
			Label: "push-constants", Layout: layout,
			Module: newDynamicShader(t, device, pushConstantComputeShader), EntryPoint: "main",
		})
		if err != nil {
			t.Fatalf("CreateComputePipeline: %v", err)
		}
		t.Cleanup(pipeline.Release)
		enc := newEncoder(t, device)
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(pipeline)
		pass.SetPushConstants(8, u32Bytes(1, 2))
		_ = pass.End()
		if _, err := enc.Finish(); err == nil {
			t.Fatal("Finish succeeded after an upload past the push constant range")
		}
		// A shader that reads push constants needs a range for its stage.
		plain := newPushConstantLayout(t, device, []*wgpu.BindGroupLayout{bgl})
		if p, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
			Label: "push-constants", Layout: plain,
			Module: newDynamicShader(t, device, pushConstantComputeShader), EntryPoint: "main",
		}); err == nil {
			p.Release()
			t.Fatal("CreateComputePipeline accepted a shader reading push constants the layout lacks")
		}
		if _, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
			PushConstantRanges: []gputypes.PushConstantRange{{Stages: wgpu.ShaderStageCompute, Start: 0, End: 128}},
		}); err == nil {
			t.Fatal("CreatePipelineLayout accepted a range past maxPushConstantSize")
		}
	})
}

func u32Bytes(words ...uint32) []byte {
	data := make([]byte, 4*len(words))
	for i, w := range words {
		binary.LittleEndian.PutUint32(data[4*i:], w)
	}
	return data
}
