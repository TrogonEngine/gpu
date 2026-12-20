// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm)

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
)

// Occlusion queries of TestOcclusionQueries.
const (
	occlusionFront     = iota // in front of the depth buffer: visible
	occlusionBehind           // behind it: every sample fails the depth test
	occlusionOffscreen        // outside the viewport: no sample at all
	occlusionBundle           // in front, drawn by a render bundle
	occlusionRewritten        // visible in the first pass, hidden in the second
	occlusionQueryCount
)

const occlusionWGSL = `
fn corner(i: u32, x: f32, z: f32) -> vec4<f32> {
	var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
	return vec4<f32>(p[i].x + x, p[i].y, z, 1.0);
}

@vertex
fn vs_front(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return corner(i, 0.0, 0.25);
}

@vertex
fn vs_behind(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return corner(i, 0.0, 0.75);
}

@vertex
fn vs_offscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return corner(i, 8.0, 0.25);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
	return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
`

// TestOcclusionQueries draws into a depth buffer cleared to 0.5 with depth
// test less: a triangle at depth 0.25 covering the target passes samples,
// one at 0.75 fails the depth test and one outside the viewport makes no
// sample, so the resolved results are non-zero, zero and zero. A query
// written again by a later pass holds that pass's result, so the backend
// reset it in between. Debug groups and markers on the encoder, the pass and
// a render bundle go along without breaking the recording (with the
// validation layer, VK_EXT_debug_utils labels).
func TestOcclusionQueries(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		querySet, err := device.CreateQuerySet(&wgpu.QuerySetDescriptor{
			Label: "occlusion", Type: wgpu.QueryTypeOcclusion, Count: occlusionQueryCount,
		})
		if err != nil {
			t.Skipf("no occlusion query sets: %v", err)
		}
		t.Cleanup(querySet.Release)
		const depthFormat = gputypes.TextureFormatDepth32Float
		_, colorView := newReadbackTexture(t, device, "occlusion-color", gputypes.TextureFormatRGBA8Unorm,
			wgpu.TextureUsageRenderAttachment)
		_, depthView := newReadbackTexture(t, device, "occlusion-depth", depthFormat, wgpu.TextureUsageRenderAttachment)
		pipelines := newOcclusionPipelines(t, device, depthFormat)

		bundleEnc, err := device.CreateRenderBundleEncoder(&wgpu.RenderBundleEncoderDescriptor{
			Label:              "occlusion-bundle",
			ColorFormats:       []gputypes.TextureFormat{gputypes.TextureFormatRGBA8Unorm},
			DepthStencilFormat: depthFormat,
			SampleCount:        1,
		})
		if err != nil {
			t.Fatalf("CreateRenderBundleEncoder: %v", err)
		}
		bundleEnc.PushDebugGroup("bundle")
		bundleEnc.InsertDebugMarker("bundle draw")
		bundleEnc.SetPipeline(pipelines["vs_front"])
		bundleEnc.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		bundleEnc.PopDebugGroup()
		bundle, err := bundleEnc.Finish(nil)
		if err != nil {
			t.Fatalf("RenderBundleEncoder.Finish: %v", err)
		}
		t.Cleanup(bundle.Release)

		resolve := newPublicBuffer(t, device, occlusionQueryCount*8,
			wgpu.BufferUsageQueryResolve|wgpu.BufferUsageCopySrc)
		staging := newPublicBuffer(t, device, occlusionQueryCount*8,
			wgpu.BufferUsageCopyDst|wgpu.BufferUsageMapRead)

		enc := newEncoder(t, device)
		enc.PushDebugGroup("occlusion")
		enc.InsertDebugMarker("passes")
		draws := [][]occlusionDraw{
			{
				{occlusionFront, "vs_front"},
				{occlusionBehind, "vs_behind"},
				{occlusionOffscreen, "vs_offscreen"},
				{occlusionBundle, ""},
				{occlusionRewritten, "vs_front"},
			},
			{{occlusionRewritten, "vs_behind"}},
		}
		for i, passDraws := range draws {
			pass, err := enc.BeginRenderPass(&wgpu.RenderPassDescriptor{
				Label: "occlusion",
				ColorAttachments: []wgpu.RenderPassColorAttachment{{
					View: colorView, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
				}},
				DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
					View: depthView, DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore,
					DepthClearValue: 0.5,
				},
				OcclusionQuerySet: querySet,
			})
			if err != nil {
				t.Fatalf("BeginRenderPass %d: %v", i, err)
			}
			pass.PushDebugGroup("draws")
			for _, d := range passDraws {
				pass.InsertDebugMarker(d.entry)
				pass.BeginOcclusionQuery(d.query)
				if d.entry == "" {
					pass.ExecuteBundles(bundle)
				} else {
					pass.SetPipeline(pipelines[d.entry])
					pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
				}
				pass.EndOcclusionQuery()
			}
			pass.PopDebugGroup()
			if err := pass.End(); err != nil {
				t.Fatalf("End %d: %v", i, err)
			}
		}
		enc.ResolveQuerySet(querySet, 0, occlusionQueryCount, resolve, 0)
		enc.CopyBufferToBuffer(resolve, 0, staging, 0, occlusionQueryCount*8)
		enc.PopDebugGroup()
		submit(t, device, enc)

		got := readQueryTicks(t, staging, occlusionQueryCount)
		for query, visible := range []bool{
			occlusionFront: true, occlusionBehind: false, occlusionOffscreen: false,
			occlusionBundle: true, occlusionRewritten: false,
		} {
			if visible != (got[query] != 0) {
				t.Errorf("query %d = %d, want visible = %v (all results: %v)", query, got[query], visible, got)
			}
		}
	})
}

type occlusionDraw struct {
	query uint32
	entry string // vertex entry point; "" executes the bundle
}

// newOcclusionPipelines returns a pipeline per vertex entry point of
// occlusionWGSL, testing depth less without writing it.
func newOcclusionPipelines(t *testing.T, device *wgpu.Device, depthFormat gputypes.TextureFormat) map[string]*wgpu.RenderPipeline {
	t.Helper()
	shader, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{Label: "occlusion", WGSL: occlusionWGSL})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	t.Cleanup(shader.Release)
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: "occlusion"})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	t.Cleanup(layout.Release)
	pipelines := map[string]*wgpu.RenderPipeline{}
	for _, entry := range []string{"vs_front", "vs_behind", "vs_offscreen"} {
		pipeline, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
			Label:  entry,
			Layout: layout,
			Vertex: wgpu.VertexState{Module: shader, EntryPoint: entry},
			Fragment: &wgpu.FragmentState{Module: shader, EntryPoint: "fs", Targets: []gputypes.ColorTargetState{
				{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll},
			}},
			DepthStencil: &wgpu.DepthStencilState{
				Format:       depthFormat,
				DepthCompare: gputypes.CompareFunctionLess,
				StencilFront: wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
				StencilBack:  wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
			},
			Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
			Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
		})
		if err != nil {
			t.Fatalf("CreateRenderPipeline %s: %v", entry, err)
		}
		t.Cleanup(pipeline.Release)
		pipelines[entry] = pipeline
	}
	return pipelines
}
