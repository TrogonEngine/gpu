//go:build integration && !(js && wasm)

package wgpu_test

import (
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
)

// TestVulkanBindingArray draws one triangle over a row of pixels. Each pixel
// picks its texture from the array with its own index, held in a variable, so
// the test fails if an index is not marked as different between pixels, if a
// slot past the last view is empty, or if an index past the end is not held
// back.
func TestVulkanBindingArray(t *testing.T) {
	d := openVulkan(t, gw.FeatureBindlessTextures)
	const views, room, width = 40, 48, 64
	colour := func(i int) uint32 { return 0xff000000 | uint32(i*5)<<16 | uint32(255-i)<<8 | uint32(i) }
	list := make([]*gw.TextureView, views)
	for i := range list {
		texture := must(d.CreateTexture(&gw.TextureDescriptor{
			Size: gw.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
			Dimension: gw.TextureDimension2D, Format: gw.TextureFormatRGBA8Unorm, Usage: gw.TextureUsageTextureBinding | gw.TextureUsageCopyDst,
		}))(t)
		c := colour(i)
		if err := d.Queue().WriteTexture(&gw.ImageCopyTexture{Texture: texture}, []byte{byte(c), byte(c >> 8), byte(c >> 16), byte(c >> 24)},
			&gw.ImageDataLayout{BytesPerRow: 4, RowsPerImage: 1}, &gw.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1}); err != nil {
			t.Fatal(err)
		}
		list[i] = must(d.CreateTextureView(texture, nil))(t)
	}
	entries := []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gw.ShaderStageFragment, Texture: &gputypes.TextureBindingLayout{SampleType: gputypes.TextureSampleTypeFloat, ViewDimension: gputypes.TextureViewDimension2D}},
		{Binding: 1, Visibility: gw.ShaderStageFragment, Sampler: &gputypes.SamplerBindingLayout{Type: gputypes.SamplerBindingTypeFiltering}},
	}
	bgl := must(d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: entries, Arrays: []gw.BindingArray{{Binding: 0, Count: room}}}))(t)
	limit := d.MaxBindingArrayTextures()
	t.Logf("textures in arrays: %d", limit)
	if l, err := d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: entries, Arrays: []gw.BindingArray{{Binding: 0, Count: limit + 1}}}); limit < room || err == nil {
		t.Errorf("limit %d is not kept: layout %v, error %v", limit, l, err)
	}
	// Two layouts that fit alone are too much for one pipeline.
	half := must(d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: entries, Arrays: []gw.BindingArray{{Binding: 0, Count: limit/2 + 1}}}))(t)
	if l, err := d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{half, half}}); err == nil {
		l.Release()
		t.Errorf("a pipeline layout takes %d textures in arrays, and the limit is %d", 2*(limit/2+1), limit)
	}
	plain := must(d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{Entries: entries}))(t)
	layout := must(d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{bgl}}))(t)
	plainLayout := must(d.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{BindGroupLayouts: []*gw.BindGroupLayout{plain}}))(t)
	sampler := must(d.CreateSampler(nil))(t)
	create := func(size string) (*gw.ShaderModule, error) {
		return d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: `
enable wgpu_binding_array;
@group(0) @binding(0) var maps: binding_array<texture_2d<f32>` + size + `>;
@group(0) @binding(1) var samp: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
	var slot = u32(at.x);
	if slot >= 60u { slot = 1000000u; }
	return textureSampleLevel(maps[slot], samp, vec2(0.5), 0.0);
}`})
	}
	if m, err := create(""); err == nil {
		m.Release()
		t.Error("accepted an array without a size, whose index nothing can check")
	}
	module := func(size int) *gw.ShaderModule { return must(create(fmt.Sprintf(", %d", size)))(t) }
	describe := func(layout *gw.PipelineLayout, m *gw.ShaderModule) *gw.RenderPipelineDescriptor {
		return &gw.RenderPipelineDescriptor{
			Layout: layout, Vertex: gw.VertexState{Module: m, EntryPoint: "vs"},
			Fragment: &gw.FragmentState{Module: m, EntryPoint: "fs", Targets: []gputypes.ColorTargetState{{
				Format: gw.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
			Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList}, Multisample: gputypes.MultisampleState{Count: 1, Mask: ^uint64(0)},
		}
	}
	sized := module(room)
	pipeline := must(d.CreateRenderPipeline(describe(layout, sized)))(t)
	for name, bad := range map[string]*gw.RenderPipelineDescriptor{
		"a layout without the array": describe(plainLayout, sized),
		"an array longer than room":  describe(layout, module(room+1)),
	} {
		if p, err := d.CreateRenderPipeline(bad); err == nil {
			p.Release()
			t.Errorf("accepted %s", name)
		}
	}
	samplerEntry := []gw.BindGroupEntry{{Binding: 1, Sampler: sampler}}
	for name, bad := range map[string][]gw.TextureArray{
		"no array":       nil,
		"no views":       {{Binding: 0}},
		"too many views": {{Binding: 0, Views: append(append([]*gw.TextureView(nil), list...), list...)}},
		"wrong binding":  {{Binding: 1, Views: list}},
		"a nil view":     {{Binding: 0, Views: []*gw.TextureView{nil}}},
	} {
		if g, err := d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: bgl, Entries: samplerEntry, TextureArrays: bad}); err == nil {
			g.Release()
			t.Errorf("accepted %s", name)
		}
	}
	// The group must keep the views alive on its own, and freeing a group must
	// free its pool: make and drop a few first.
	for range 3 {
		g, err := d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: bgl, Entries: samplerEntry, TextureArrays: []gw.TextureArray{{Binding: 0, Views: list[:3]}}})
		if err != nil {
			t.Fatal(err)
		}
		g.Release()
	}
	group := must(d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: bgl, Entries: samplerEntry, TextureArrays: []gw.TextureArray{{Binding: 0, Views: list}}}))(t)
	target := must(d.CreateTexture(&gw.TextureDescriptor{
		Size: gw.Extent3D{Width: width, Height: 1, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
		Dimension: gw.TextureDimension2D, Format: gw.TextureFormatRGBA8Unorm, Usage: gw.TextureUsageRenderAttachment | gw.TextureUsageCopySrc,
	}))(t)
	view := must(d.CreateTextureView(target, nil))(t)
	encoder, err := d.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	pass, err := encoder.BeginRenderPass(&gw.RenderPassDescriptor{ColorAttachments: []gw.RenderPassColorAttachment{{
		View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}}})
	if err != nil {
		t.Fatal(err)
	}
	pass.SetPipeline(pipeline)
	pass.SetBindGroup(0, group, nil)
	pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	submit(t, d, encoder)
	for x, got := range readTexture(t, d, target, width, 1) {
		want := colour(0) // an empty slot repeats the first view
		if x < views {
			want = colour(x)
		}
		if got != want {
			t.Errorf("pixel %d = %08x, want %08x", x, got, want)
		}
	}
}

// A device without the feature refuses the layout and the shader.
func TestVulkanBindingArrayNeedsFeature(t *testing.T) {
	d := openVulkan(t)
	if l, err := d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{Binding: 0, Visibility: gw.ShaderStageFragment, Texture: &gputypes.TextureBindingLayout{SampleType: gputypes.TextureSampleTypeFloat}}},
		Arrays:  []gw.BindingArray{{Binding: 0, Count: 4}},
	}); err == nil {
		l.Release()
		t.Error("accepted the layout")
	}
	if m, err := d.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: `
enable wgpu_binding_array;
@group(0) @binding(0) var maps: binding_array<texture_2d<f32>, 4>;
@fragment fn fs() -> @location(0) vec4<f32> { return textureLoad(maps[0], vec2(0), 0); }`}); err == nil {
		m.Release()
		t.Error("accepted the shader")
	}
}

// BenchmarkVulkanBindingArrayGroup measures how long it takes to make a group
// with 4096 textures, which a renderer does whenever its set of textures
// changes.
func BenchmarkVulkanBindingArrayGroup(b *testing.B) {
	d := openVulkan(b, gw.FeatureBindlessTextures)
	const room = 4096
	views := make([]*gw.TextureView, room)
	for i := range views {
		texture := must(d.CreateTexture(&gw.TextureDescriptor{
			Size: gw.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
			Dimension: gw.TextureDimension2D, Format: gw.TextureFormatRGBA8Unorm, Usage: gw.TextureUsageTextureBinding,
		}))(b)
		views[i] = must(d.CreateTextureView(texture, nil))(b)
	}
	layout := must(d.CreateBindGroupLayout(&gw.BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{Binding: 0, Visibility: gw.ShaderStageFragment, Texture: &gputypes.TextureBindingLayout{
			SampleType: gputypes.TextureSampleTypeFloat, ViewDimension: gputypes.TextureViewDimension2D}}},
		Arrays: []gw.BindingArray{{Binding: 0, Count: room}},
	}))(b)
	for b.Loop() {
		group, err := d.CreateBindGroup(&gw.BindGroupDescriptor{Layout: layout, TextureArrays: []gw.TextureArray{{Binding: 0, Views: views}}})
		if err != nil {
			b.Fatal(err)
		}
		group.Release()
	}
}
