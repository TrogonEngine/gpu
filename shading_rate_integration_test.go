//go:build integration && !(js && wasm)

package wgpu_test

import (
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
)

// The fragment shader counts its runs and paints where each one stood, so all
// pixels of a block have one colour.
const shadingRateWGSL = `
@group(0) @binding(0) var<storage, read_write> runs: atomic<u32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn paint(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
	atomicAdd(&runs, 1u);
	return vec4(floor(at.xy) / 255.0, 0.0, 1.0);
}
@fragment fn rates(@builtin(position) at: vec4<f32>) -> @location(0) vec4<u32> {
	if at.x < 2.0 { return vec4(10u); } // 4x4
	if at.x < 4.0 { return vec4(1u); }  // 1x2
	return vec4(0u);
}`

func TestVulkanShadingRate(t *testing.T) {
	d := openVulkan(t, gw.FeatureVariableRateShading)
	const size = 128
	tileW, tileH := d.ShadingRateTileSize()
	t.Logf("tiles of %dx%d pixels", tileW, tileH)
	if tileW != 16 || tileH != 16 {
		t.Skip("the picture below is for tiles of 16x16 pixels")
	}
	module := must(d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: shadingRateWGSL}))(t)
	bgl := must(d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gw.ShaderStageFragment, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}}}}))(t)
	layout := must(d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{bgl}}))(t)
	runs := must(d.CreateBuffer(&gw.BufferDescriptor{Size: 4, Usage: gw.BufferUsageStorage | gw.BufferUsageCopySrc | gw.BufferUsageCopyDst}))(t)
	stage := must(d.CreateBuffer(&gw.BufferDescriptor{Size: 4, Usage: gw.BufferUsageMapRead | gw.BufferUsageCopyDst}))(t)
	group := must(d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: bgl, Entries: []gw.BindGroupEntry{{Binding: 0, Buffer: runs, Size: 4}}}))(t)
	texture := func(format gputypes.TextureFormat, side, samples uint32, usage gputypes.TextureUsage) (*gw.Texture, *gw.TextureView) {
		x := must(d.CreateTexture(&gw.TextureDescriptor{Size: gw.Extent3D{Width: side, Height: side, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: samples,
			Dimension: gw.TextureDimension2D, Format: format, Usage: usage | gw.TextureUsageRenderAttachment}))(t)
		return x, must(d.CreateTextureView(x, nil))(t)
	}
	target, view := texture(gw.TextureFormatRGBA8Unorm, size, 1, gw.TextureUsageCopySrc)
	_, spare := texture(gw.TextureFormatRGBA8Unorm, size, 1, 0)
	_, multi := texture(gw.TextureFormatRGBA8Unorm, size, 4, 0)
	_, spareMulti := texture(gw.TextureFormatRGBA8Unorm, size, 4, 0)
	_, rates := texture(gputypes.TextureFormatR8Uint, size/16, 1, gw.TextureUsageShadingRate)
	_, small := texture(gputypes.TextureFormatR8Uint, size/16-1, 1, gw.TextureUsageShadingRate)
	_, plain := texture(gputypes.TextureFormatR8Uint, size/16, 1, 0)
	pipeline := func(entry string, format gputypes.TextureFormat, samples uint32, tiles bool) *gw.RenderPipeline {
		return must(d.CreateRenderPipeline(&gw.RenderPipelineDescriptor{Layout: layout, Vertex: gw.VertexState{Module: module, EntryPoint: "vs"},
			Fragment:  &gw.FragmentState{Module: module, EntryPoint: entry, Targets: []gputypes.ColorTargetState{{Format: format, WriteMask: gputypes.ColorWriteMaskAll}}},
			Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList}, Multisample: gputypes.MultisampleState{Count: samples, Mask: ^uint64(0)},
			ShadingRate: tiles}))(t)
	}
	fill := pipeline("rates", gputypes.TextureFormatR8Uint, 1, false)
	paint := map[string]*gw.RenderPipeline{}
	for _, samples := range []uint32{1, 4} {
		for _, tiles := range []bool{false, true} {
			paint[fmt.Sprintf("%d %t", samples, tiles)] = pipeline("paint", gw.TextureFormatRGBA8Unorm, samples, tiles)
		}
	}
	pass := func(e *gw.CommandEncoder, to, resolve, tiles *gw.TextureView, p *gw.RenderPipeline, rate gw.ShadingRate) error {
		x, err := e.BeginRenderPass(&gw.RenderPassDescriptor{ColorAttachments: []gw.RenderPassColorAttachment{{View: to, ResolveTarget: resolve,
			LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}}, ShadingRate: tiles})
		if err != nil {
			return err
		}
		x.SetPipeline(p)
		x.SetBindGroup(0, group, nil)
		if rate != gw.ShadingRate1x1 {
			x.SetShadingRate(rate)
		}
		x.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		return x.End()
	}
	shoot := func(samples uint32, tiles bool, rate gw.ShadingRate) (uint32, []uint32) {
		t.Helper()
		if err := d.Queue().WriteBuffer(runs, 0, make([]byte, 4)); err != nil {
			t.Fatal(err)
		}
		e, err := d.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatal(err)
		}
		var tileView, resolve *gw.TextureView
		if tiles {
			tileView = rates
			if err := pass(e, rates, nil, nil, fill, gw.ShadingRate1x1); err != nil {
				t.Fatal(err)
			}
		}
		// Two passes read the same rates one after the other.
		targets := []*gw.TextureView{spare, view}
		if samples > 1 {
			targets = []*gw.TextureView{spareMulti, multi}
		}
		for i, to := range targets {
			if resolve = nil; samples > 1 && i == 1 {
				resolve = view
			}
			if err := pass(e, to, resolve, tileView, paint[fmt.Sprintf("%d %t", samples, tiles)], rate); err != nil {
				t.Fatal(err)
			}
		}
		e.CopyBufferToBuffer(runs, 0, stage, 0, 4)
		submit(t, d, e)
		return binary.LittleEndian.Uint32(readBuffer(t, stage, 4)) / 2, readTexture(t, d, target, size, size)
	}
	blocks := func(name string, pix []uint32, block func(x, y int) (int, int)) {
		t.Helper()
		for y := range size {
			for x := range size {
				w, h := block(x, y)
				if got, want := pix[y*size+x], pix[y/h*h*size+x/w*w]; got != want {
					t.Fatalf("%s: pixel %d,%d is %#x, and its %dx%d block %#x", name, x, y, got, w, h, want)
				}
			}
		}
	}
	const all = size * size
	for _, c := range []struct {
		samples uint32
		tiles   bool
		rate    gw.ShadingRate
		w, h    int
	}{{1, false, gw.ShadingRate1x1, 1, 1}, {1, false, gw.ShadingRate2x1, 2, 1}, {1, false, gw.ShadingRate1x2, 1, 2}, {1, false, gw.ShadingRate2x2, 2, 2},
		{1, false, gw.ShadingRate4x4, 4, 4}, {4, false, gw.ShadingRate1x1, 1, 1}, {4, false, gw.ShadingRate2x2, 2, 2}} {
		name := fmt.Sprint(c)
		n, pix := shoot(c.samples, c.tiles, c.rate)
		// The full-screen triangle has its long edge outside the picture, so
		// each block runs once.
		if want := uint32(all / c.w / c.h); n != want {
			t.Errorf("%s: %d runs, want %d", name, n, want)
		}
		blocks(name, pix, func(int, int) (int, int) { return c.w, c.h })
		if c.w == 1 && pix[size+1] != 0xff000101 {
			t.Errorf("%s: pixel 1,1 is %#x", name, pix[size+1])
		}
	}
	tiled := func(x, _ int) (int, int) {
		switch x / 16 {
		case 0, 1:
			return 4, 4
		case 2, 3:
			return 1, 2
		}
		return 1, 1
	}
	n, pix := shoot(1, true, gw.ShadingRate1x1)
	if want := uint32(all/4/16 + all/4/2 + all/2); n != want {
		t.Errorf("tiles: %d runs, want %d", n, want)
	}
	blocks("tiles", pix, tiled)
	if pix[127] == pix[126] || pix[40] == pix[41] {
		t.Error("tiles: the fine part is not fine")
	}
	// The coarser of the two rates counts, on each axis.
	n, pix = shoot(1, true, gw.ShadingRate2x1)
	if want := uint32(all/4/16 + all/4/4 + all/2/2); n != want {
		t.Errorf("tiles and draw: %d runs, want %d", n, want)
	}
	blocks("tiles and draw", pix, func(x, y int) (int, int) { w, h := tiled(x, y); return max(w, 2), h })
	if n, pix = shoot(1, true, gw.ShadingRate2x1|gw.ShadingRateFixed); n != all/2 {
		t.Errorf("a fixed rate: %d runs, want %d", n, all/2)
	}
	blocks("a fixed rate", pix, func(int, int) (int, int) { return 2, 1 })
	if n, _ = shoot(4, true, gw.ShadingRate1x1); n >= all {
		t.Errorf("tiles with four samples: %d runs", n)
	}

	for name, bad := range map[string]func(e *gw.CommandEncoder) error{
		"a pipeline without the texture": func(e *gw.CommandEncoder) error {
			return pass(e, view, nil, rates, paint["1 false"], gw.ShadingRate1x1)
		},
		"a pipeline that wants a texture": func(e *gw.CommandEncoder) error { return pass(e, view, nil, nil, paint["1 true"], gw.ShadingRate1x1) },
		"rates that leave a border":       func(e *gw.CommandEncoder) error { return pass(e, view, nil, small, paint["1 true"], gw.ShadingRate1x1) },
		"a texture without the usage":     func(e *gw.CommandEncoder) error { return pass(e, view, nil, plain, paint["1 true"], gw.ShadingRate1x1) },
		"a rate that does not exist":      func(e *gw.CommandEncoder) error { return pass(e, view, nil, nil, paint["1 false"], 2) },
	} {
		e, err := d.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatal(err)
		}
		if err = bad(e); err == nil {
			_, err = e.Finish()
		} else {
			e.DiscardEncoding()
		}
		if err == nil {
			t.Errorf("accepted %s", name)
		} else {
			t.Log(err)
		}
	}
	if x, err := d.CreateTexture(&gw.TextureDescriptor{Size: gw.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
		Dimension: gw.TextureDimension2D, Format: gw.TextureFormatRGBA8Unorm, Usage: gw.TextureUsageShadingRate}); err == nil {
		x.Release()
		t.Error("accepted rates in RGBA8Unorm")
	}
}

func TestVulkanShadingRateNeedsFeature(t *testing.T) {
	d := openVulkan(t)
	if w, h := d.ShadingRateTileSize(); w != 0 || h != 0 {
		t.Error("tiles without the feature", w, h)
	}
	if x, err := d.CreateTexture(&gw.TextureDescriptor{Size: gw.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
		Dimension: gw.TextureDimension2D, Format: gputypes.TextureFormatR8Uint, Usage: gw.TextureUsageShadingRate}); err == nil {
		x.Release()
		t.Error("accepted a shading rate texture")
	}
}
