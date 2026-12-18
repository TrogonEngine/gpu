//go:build !(js && wasm)

package software

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// smallTrianglesWGSL draws a 32x32 grid of small triangles, one per cell,
// from vertex_index, each with its own color: the per-triangle cost of the
// vertex path (shading, primitive assembly, the viewport transform, clipping)
// outweighs their few fragments.
const smallTrianglesWGSL = `
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    let tri = i / 3u;
    let cell = vec2f(f32(tri % 32u), f32(tri / 32u)) / 16.0 - vec2f(1.0);
    var corner = array<vec2f, 3>(vec2f(0.0, 0.0), vec2f(0.05, 0.0), vec2f(0.0, 0.05));
    let p = cell + corner[i % 3u];
    return VOut(vec4f(p, 0.5, 1.0), vec4f(cell * 0.5 + vec2f(0.5), 0.25, 1.0));
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4f {
    return in.color;
}
`

// BenchmarkSmallTrianglesDraw draws 1024 small triangles into a 128x128
// target through the SPIR-V vertex path.
func BenchmarkSmallTrianglesDraw(b *testing.B) {
	backend := NewBackend()
	instance, _ := backend.CreateInstance(&hal.InstanceDescriptor{})
	defer instance.Destroy()
	adapters := instance.EnumerateAdapters(nil)
	openDev, _ := adapters[0].Adapter.Open(0, gputypes.DefaultLimits())
	defer openDev.Device.Destroy()
	dev := openDev.Device.(*Device)

	const size = 128
	_, dstView := newShaderTexture(b, dev, size, size, gputypes.TextureFormatRGBA8Unorm, [4]byte{})
	s := &shaderDraw{
		dev:       dev,
		pipeline:  newShaderPipeline(b, dev, smallTrianglesWGSL, gputypes.TextureFormatRGBA8Unorm, nil),
		dstView:   dstView,
		vertCount: 3 * 32 * 32,
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		s.draw(b)
	}
}

// smallTrianglesBufferWGSL draws what smallTrianglesWGSL draws from vertex
// buffer attributes: a position and a color per vertex.
const smallTrianglesBufferWGSL = `
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
}

@vertex
fn vs_main(@location(0) p: vec2f, @location(1) color: vec4f) -> VOut {
    return VOut(vec4f(p, 0.5, 1.0), color);
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4f {
    return in.color;
}
`

// BenchmarkSmallTrianglesVertexBuffer draws the 1024 small triangles of
// BenchmarkSmallTrianglesDraw from a vertex buffer (vec2f position, vec4f
// color) into a 128x128 target.
func BenchmarkSmallTrianglesVertexBuffer(b *testing.B) {
	backend := NewBackend()
	instance, _ := backend.CreateInstance(&hal.InstanceDescriptor{})
	defer instance.Destroy()
	adapters := instance.EnumerateAdapters(nil)
	openDev, _ := adapters[0].Adapter.Open(0, gputypes.DefaultLimits())
	defer openDev.Device.Destroy()
	dev := openDev.Device.(*Device)

	const size, cells, stride = 128, 32, 6 * 4
	corners := [3][2]float32{{0, 0}, {0.05, 0}, {0, 0.05}}
	data := make([]byte, 0, cells*cells*3*stride)
	for tri := range cells * cells {
		cx, cy := float32(tri%cells)/16-1, float32(tri/cells)/16-1
		for _, c := range corners {
			for _, f := range []float32{cx + c[0], cy + c[1], cx*0.5 + 0.5, cy*0.5 + 0.5, 0.25, 1} {
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(f))
			}
		}
	}
	vb, err := dev.CreateBuffer(&hal.BufferDescriptor{Size: uint64(len(data)), Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	vb.(*Buffer).WriteData(0, data)
	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: smallTrianglesBufferWGSL}})
	if err != nil {
		b.Fatalf("CreateShaderModule: %v", err)
	}
	pipeline, err := dev.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
		Vertex: hal.VertexState{Module: sm, EntryPoint: "vs_main", Buffers: []gputypes.VertexBufferLayout{{
			ArrayStride: stride, StepMode: gputypes.VertexStepModeVertex,
			Attributes: []gputypes.VertexAttribute{
				{Format: gputypes.VertexFormatFloat32x2, Offset: 0, ShaderLocation: 0},
				{Format: gputypes.VertexFormatFloat32x4, Offset: 8, ShaderLocation: 1},
			},
		}}},
		Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
		Fragment: &hal.FragmentState{Module: sm, EntryPoint: "fs_main",
			Targets: []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
	})
	if err != nil {
		b.Fatalf("CreateRenderPipeline: %v", err)
	}
	_, dstView := newShaderTexture(b, dev, size, size, gputypes.TextureFormatRGBA8Unorm, [4]byte{})

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		enc, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass := enc.BeginRenderPass(&hal.RenderPassDescriptor{ColorAttachments: []hal.RenderPassColorAttachment{{
			View: dstView, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore, ClearValue: gputypes.Color{A: 1},
		}}})
		pass.SetPipeline(pipeline)
		pass.SetVertexBuffer(0, vb, 0)
		pass.Draw(gputypes.DrawArgs{VertexCount: cells * cells * 3, InstanceCount: 1})
		pass.End()
		submit(b, enc)
	}
}
