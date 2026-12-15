//go:build !(js && wasm)

package software

import (
	"bytes"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// quadBandsWGSL draws, from vertex_index alone, triangles that overlap one
// another and the target's edges, at hashed positions and depths. Every
// fragment entry point takes a derivative or an implicit-LOD sample, so the
// draws run in quads (drawQuads).
const quadBandsWGSL = `
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) shade: f32,
}

fn hash(n: u32) -> f32 {
    var x = n * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x & 0xffffu) / 65535.0;
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    let tri = i / 3u;
    let k = i % 3u;
    let p = vec2<f32>(hash(tri * 7u + k * 2u), hash(tri * 7u + k * 2u + 1u)) * 2.6 - 1.3;
    var o: VOut;
    o.pos = vec4<f32>(p, hash(tri * 7u + 6u), 1.0);
    o.uv = p;
    o.shade = f32(tri) / 32.0;
    return o;
}

@fragment
fn fs_blend(in: VOut) -> @location(0) vec4<f32> {
    let d = dpdx(in.uv.x) * 40.0;
    if (fract(in.uv.x * 9.0 + in.uv.y * 4.0) < 0.12) {
        discard;
    }
    return vec4<f32>(fract(in.uv * 5.0), in.shade + d, 0.55);
}

@fragment
fn fs_tex(in: VOut) -> @location(0) vec4<f32> {
    let c = textureSample(tex, samp, in.uv * 0.5 + 0.5);
    return vec4<f32>(c.rgb, 0.7);
}

struct Targets {
    @location(0) first: vec4<f32>,
    @location(1) second: vec4<f32>,
}

@fragment
fn fs_mrt(in: VOut) -> Targets {
    let c = textureSample(tex, samp, in.uv * 0.5 + 0.5);
    return Targets(vec4<f32>(c.rgb, 0.6), vec4<f32>(fwidth(in.uv) * 20.0, in.shade, 0.8));
}

@group(1) @binding(0) var<storage, read_write> counter: array<u32>;

@fragment
fn fs_count(in: VOut) -> @location(0) vec4<f32> {
    let d = dpdy(in.uv.y);
    counter[0] = counter[0] + 1u;
    counter[1] = u32(in.pos.x) + 1000u * u32(in.pos.y);
    return vec4<f32>(d, in.shade, 0.0, 1.0);
}
`

// quadBandsScene is one render pass of TestQuadDrawBandsMatchSerial.
type quadBandsScene struct {
	name      string
	fragment  string
	triangles uint32
	targets   int    // color attachments
	samples   uint32 // of every attachment
	depth     bool   // a depth attachment, tested "less" and written
	counter   bool   // binds fs_count's storage buffer at group 1
	viewport  *gputypes.Viewport
	scissor   *gputypes.ScissorRect
}

// TestQuadDrawBandsMatchSerial draws scenes whose fragment shaders run in
// quads serially and in 3, 4 and 7 bands of rows, with no minimum of pixels
// per band, and requires every attachment and storage buffer to come out
// byte for byte the same: overlapping blended triangles with discards, a
// depth test, a textured draw under an odd viewport and scissor, two color
// targets, four samples, and a shader that writes a storage buffer (which
// must stay serial).
func TestQuadDrawBandsMatchSerial(t *testing.T) {
	srcOver := &gputypes.BlendState{
		Color: gputypes.BlendComponent{Operation: gputypes.BlendOperationAdd, SrcFactor: gputypes.BlendFactorSrcAlpha, DstFactor: gputypes.BlendFactorOneMinusSrcAlpha},
		Alpha: gputypes.BlendComponent{Operation: gputypes.BlendOperationAdd, SrcFactor: gputypes.BlendFactorOne, DstFactor: gputypes.BlendFactorOneMinusSrcAlpha},
	}
	scenes := []quadBandsScene{
		{name: "overlapping blended", fragment: "fs_blend", triangles: 24, targets: 1, samples: 1},
		{name: "depth tested", fragment: "fs_blend", triangles: 24, targets: 1, samples: 1, depth: true},
		{name: "odd viewport and scissor", fragment: "fs_tex", triangles: 12, targets: 1, samples: 1,
			viewport: &gputypes.Viewport{X: 3, Y: 5, Width: 190, Height: 131, MaxDepth: 1},
			scissor:  &gputypes.ScissorRect{X: 13, Y: 7, Width: 150, Height: 101}},
		{name: "two targets", fragment: "fs_mrt", triangles: 16, targets: 2, samples: 1},
		{name: "four samples", fragment: "fs_blend", triangles: 16, targets: 1, samples: 4},
		{name: "storage writes", fragment: "fs_count", triangles: 16, targets: 1, samples: 1},
	}
	scenes[5].counter = true

	oldBands, oldMin := quadDrawBands, quadBandMinPixels
	defer func() { quadDrawBands, quadBandMinPixels = oldBands, oldMin }()

	for _, sc := range scenes {
		t.Run(sc.name, func(t *testing.T) {
			quadDrawBands, quadBandMinPixels = func() int { return 1 }, oldMin
			want := drawQuadBandsScene(t, sc, srcOver)
			for _, bands := range []int{3, 4, 7} {
				quadDrawBands, quadBandMinPixels = func() int { return bands }, 1
				got := drawQuadBandsScene(t, sc, srcOver)
				for i := range want {
					if !bytes.Equal(got[i], want[i]) {
						t.Errorf("%d bands: output %d differs from the serial draw in %d bytes", bands, i, countDiff(got[i], want[i]))
					}
				}
			}
		})
	}
}

func countDiff(a, b []byte) int {
	n := max(len(a), len(b)) - min(len(a), len(b))
	for i := range min(len(a), len(b)) {
		if a[i] != b[i] {
			n++
		}
	}
	return n
}

// drawQuadBandsScene draws sc into a 203x149 target and returns the bytes of
// every color attachment, then of the storage buffer if it has one.
func drawQuadBandsScene(t *testing.T, sc quadBandsScene, blend *gputypes.BlendState) [][]byte {
	t.Helper()
	const w, h = 203, 149
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()

	// A source texture whose every texel differs, so a sample from the
	// wrong place shows.
	src, srcView := newShaderTexture(t, dev, 64, 64, gputypes.TextureFormatRGBA8Unorm, [4]byte{})
	pixels := make([]byte, 64*64*4)
	for i := range pixels {
		pixels[i] = byte(i*7 + i/256*13)
	}
	src.(*Texture).WriteData(0, pixels)
	samp, err := dev.CreateSampler(&hal.SamplerDescriptor{
		AddressModeU: gputypes.AddressModeRepeat, AddressModeV: gputypes.AddressModeRepeat,
		MagFilter: gputypes.FilterModeLinear, MinFilter: gputypes.FilterModeLinear,
	})
	if err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}

	module, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: quadBandsWGSL}})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	formats := []gputypes.TextureFormat{gputypes.TextureFormatRGBA8Unorm, gputypes.TextureFormatBGRA8Unorm}[:sc.targets]
	colorStates := make([]gputypes.ColorTargetState, len(formats))
	for i, f := range formats {
		colorStates[i] = gputypes.ColorTargetState{Format: f, WriteMask: gputypes.ColorWriteMaskAll, Blend: blend}
	}
	desc := &hal.RenderPipelineDescriptor{
		Vertex:      hal.VertexState{Module: module, EntryPoint: "vs_main"},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
		Multisample: gputypes.MultisampleState{Count: sc.samples, Mask: 0xFFFFFFFF},
		Fragment:    &hal.FragmentState{Module: module, EntryPoint: sc.fragment, Targets: colorStates},
	}
	if sc.depth {
		desc.DepthStencil = &hal.DepthStencilState{
			Format: gputypes.TextureFormatDepth24PlusStencil8, DepthWriteEnabled: true, DepthCompare: gputypes.CompareFunctionLess,
		}
	}
	pipeline, err := dev.CreateRenderPipeline(desc)
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}

	targets := make([]hal.Texture, len(formats))
	attachments := make([]hal.RenderPassColorAttachment, len(formats))
	for i, f := range formats {
		tex, err := dev.CreateTexture(&hal.TextureDescriptor{
			Size: hal.Extent3D{Width: w, Height: h, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: sc.samples,
			Dimension: gputypes.TextureDimension2D, Format: f, Usage: gputypes.TextureUsageRenderAttachment,
		})
		if err != nil {
			t.Fatalf("CreateTexture: %v", err)
		}
		view, err := dev.CreateTextureView(tex, &hal.TextureViewDescriptor{})
		if err != nil {
			t.Fatalf("CreateTextureView: %v", err)
		}
		targets[i] = tex
		attachments[i] = hal.RenderPassColorAttachment{
			View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
			ClearValue: gputypes.Color{R: 0.1, G: 0.2, B: 0.3, A: 1},
		}
	}
	rp := &hal.RenderPassDescriptor{ColorAttachments: attachments}
	if sc.depth {
		depthTex, err := dev.CreateTexture(&hal.TextureDescriptor{
			Size:   hal.Extent3D{Width: w, Height: h, DepthOrArrayLayers: 1},
			Format: gputypes.TextureFormatDepth24PlusStencil8, Usage: gputypes.TextureUsageRenderAttachment,
		})
		if err != nil {
			t.Fatalf("CreateTexture depth: %v", err)
		}
		depthView, err := dev.CreateTextureView(depthTex, &hal.TextureViewDescriptor{})
		if err != nil {
			t.Fatalf("CreateTextureView depth: %v", err)
		}
		rp.DepthStencilAttachment = &hal.RenderPassDepthStencilAttachment{
			View: depthView, DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1,
		}
	}

	var counter hal.Buffer
	groups := []hal.BindGroup{newShaderBindGroup(t, dev,
		gputypes.BindGroupEntry{Binding: 0, Resource: gputypes.TextureViewBinding{TextureView: srcView.NativeHandle()}},
		gputypes.BindGroupEntry{Binding: 1, Resource: gputypes.SamplerBinding{Sampler: samp.NativeHandle()}},
	)}
	if sc.counter {
		counter, err = dev.CreateBuffer(&hal.BufferDescriptor{Size: 8, Usage: gputypes.BufferUsageStorage})
		if err != nil {
			t.Fatalf("CreateBuffer: %v", err)
		}
		groups = append(groups, newShaderBindGroup(t, dev,
			gputypes.BindGroupEntry{Binding: 0, Resource: gputypes.BufferBinding{Buffer: counter.NativeHandle(), Size: 8}}))
	}

	enc, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	pass := enc.BeginRenderPass(rp)
	pass.SetPipeline(pipeline)
	for i, g := range groups {
		pass.SetBindGroup(uint32(i), g, nil)
	}
	if sc.viewport != nil {
		pass.SetViewport(*sc.viewport)
	}
	if sc.scissor != nil {
		pass.SetScissorRect(*sc.scissor)
	}
	pass.Draw(gputypes.DrawArgs{VertexCount: 3 * sc.triangles, InstanceCount: 1})
	pass.End()
	submit(t, enc)

	out := make([][]byte, 0, len(targets)+1)
	for _, tex := range targets {
		out = append(out, tex.(*Texture).GetData())
	}
	if counter != nil {
		data := counter.(*Buffer).GetData()
		if data[0] == 0 && data[1] == 0 {
			t.Fatalf("fs_count ran no fragment")
		}
		out = append(out, data)
	}
	return out
}

// TestWritesSharedMemory checks which fragment entry points
// shader.Module.WritesSharedMemory counts as writing memory that other
// fragments see, which keeps their draws serial.
func TestWritesSharedMemory(t *testing.T) {
	const wgsl = `
@group(0) @binding(0) var<storage, read_write> rw: array<u32>;
@group(0) @binding(1) var<storage, read> ro: array<u32>;
@group(0) @binding(2) var<storage, read_write> counter: atomic<u32>;
@group(0) @binding(3) var img: texture_storage_2d<rgba8unorm, write>;

var<private> scratch: f32;

fn store(i: u32) { rw[i] = 1u; }

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
@fragment
fn fs_local(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    var v = dpdx(p.x) + f32(ro[0]);
    scratch = v;
    v = v + scratch;
    return vec4<f32>(v);
}
@fragment
fn fs_store(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    store(u32(p.x));
    return vec4<f32>(dpdx(p.x));
}
@fragment
fn fs_atomic(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    atomicAdd(&counter, 1u);
    return vec4<f32>(dpdx(p.x));
}
@fragment
fn fs_image(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    textureStore(img, vec2<i32>(p.xy), vec4<f32>(1.0));
    return vec4<f32>(dpdx(p.x));
}
`
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()
	for entry, want := range map[string]bool{"fs_local": false, "fs_store": true, "fs_atomic": true, "fs_image": true} {
		p := newShaderPipelineEntry(t, dev, wgsl, entry)
		if got := p.(*RenderPipeline).fragment.WritesSharedMemory(entry); got != want {
			t.Errorf("WritesSharedMemory(%s) = %v, want %v", entry, got, want)
		}
	}
}

// newShaderPipelineEntry compiles wgsl and creates a pipeline of its vs_main
// and fragment entry point fragment, writing RGBA8.
func newShaderPipelineEntry(t *testing.T, dev *Device, wgsl, fragment string) hal.RenderPipeline {
	t.Helper()
	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: wgsl}})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	p, err := dev.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
		Vertex:    hal.VertexState{Module: sm, EntryPoint: "vs_main"},
		Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
		Fragment: &hal.FragmentState{Module: sm, EntryPoint: fragment, Targets: []gputypes.ColorTargetState{
			{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll},
		}},
	})
	if err != nil {
		t.Fatalf("CreateRenderPipeline %s: %v", fragment, err)
	}
	if p.(*RenderPipeline).fragment == nil {
		t.Fatalf("pipeline %s has no parsed fragment module", fragment)
	}
	return p
}
