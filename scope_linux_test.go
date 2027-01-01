//go:build integration && trogonnative && trogonimmediate && !android && (amd64 || arm64)

package wgpu_test

import (
	"os"
	"runtime/native"
	"testing"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
)

// Drive the public API all the way through core's transit barrier path.
func TestVulkanDrawScope(t *testing.T) {
	path := os.Getenv("TROGON_MODES_LIBRARY")
	if path == "" {
		t.Skip("needs trogon/verify-modes fixture")
	}
	lib, err := native.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Close()
	scope, err := lib.BindScope("render")
	if err != nil {
		t.Fatal(err)
	}
	d := openVulkan(t)
	module := must(d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: `
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(4.0*f32(i&1u)-1.0,4.0*f32(i>>1u)-1.0,0.0,1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0,1.0,0.0,1.0);
}`}))(t)
	layout := must(d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{}))(t)
	pipe := must(d.CreateRenderPipeline(&gw.RenderPipelineDescriptor{
		Layout:   layout,
		Vertex:   gw.VertexState{Module: module, EntryPoint: "vs_main"},
		Fragment: &gw.FragmentState{Module: module, EntryPoint: "fs_main", Targets: []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
	}))(t)
	target := must(d.CreateTexture(&gw.TextureDescriptor{
		Size: gw.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1, Dimension: gputypes.TextureDimension2D,
		Format: gputypes.TextureFormatRGBA8Unorm, Usage: gputypes.TextureUsageRenderAttachment | gputypes.TextureUsageCopySrc,
	}))(t)
	view := must(d.CreateTextureView(target, nil))(t)
	enc, err := d.CreateCommandEncoder(&gw.CommandEncoderDescriptor{})
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		pass, err := enc.BeginRenderPass(&gw.RenderPassDescriptor{ColorAttachments: []gw.RenderPassColorAttachment{{
			View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
		}}})
		if err != nil {
			t.Fatal(err)
		}
		pass.SetPipeline(pipe)
		if status, ok := pass.RunVulkanDrawScope(scope, 0, 7, 0, false); !ok || status != 37 {
			t.Fatalf("status=%d ran=%t", status, ok)
		}
		if err := pass.End(); err != nil {
			t.Fatal(err)
		}
		if _, ok := pass.RunVulkanDrawScope(scope, 0, 1, 0, false); ok {
			t.Fatal("entered an ended pass")
		}
	}
	submit(t, d, enc)
	for i, pixel := range readTexture(t, d, target, 8, 8) {
		if pixel != 0xff00ff00 {
			t.Fatalf("pixel %d got %#x, want green", i, pixel)
		}
	}
}
