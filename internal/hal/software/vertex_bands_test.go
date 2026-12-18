//go:build !(js && wasm)

package software

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// vertexBandsWGSL reads vertex_index, instance_index and per-vertex and
// per-instance attributes, and passes float, linear and flat integer
// varyings, so a vertex shaded with the wrong inputs or into the wrong
// slot shows in the pixels.
const vertexBandsWGSL = `
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) col: vec4f,
    @location(1) @interpolate(flat) k: u32,
    @location(2) @interpolate(linear) t: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32, @builtin(instance_index) inst: u32,
           @location(0) p: vec2f, @location(1) c: vec4f, @location(2) k: u32, @location(3) off: vec2f) -> VOut {
    let wobble = vec2f(sin(f32(i) * 0.37), cos(f32(i) * 0.11)) * 0.01;
    return VOut(vec4f(p + off + wobble, 0.2 + 0.1 * f32(inst), 1.0 + f32(i % 3u) * 0.25),
                c, k ^ (i * 2654435761u) ^ inst, vec2f(f32(i % 7u), f32(inst)) / 7.0);
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4f {
    return vec4f(fract(in.col.xy + in.t), in.col.z, f32(in.k & 255u) / 255.0);
}
`

type vertexBandsScene struct {
	name      string
	topology  gputypes.PrimitiveTopology
	vertices  uint32 // in the vertex buffer
	draw      uint32 // vertex or index count
	instances uint32
	indexed   bool // a 16-bit index buffer with primitive restarts
}

// TestVertexShadeWorkersMatchSerial draws scenes with the vertex stage on
// 1 goroutine and on 2, 3, 4 and 7, and requires identical pixels: a
// triangle list, an instanced draw whose instances fall across bands, an
// indexed strip with primitive restarts, and a draw whose count is not a
// multiple of the bands.
func TestVertexShadeWorkersMatchSerial(t *testing.T) {
	scenes := []vertexBandsScene{
		{name: "triangle list", topology: gputypes.PrimitiveTopologyTriangleList, vertices: 1200, draw: 1200, instances: 1},
		{name: "instanced", topology: gputypes.PrimitiveTopologyTriangleList, vertices: 300, draw: 297, instances: 5},
		{name: "indexed strip with restarts", topology: gputypes.PrimitiveTopologyTriangleStrip, vertices: 600, draw: 700, instances: 2, indexed: true},
		{name: "odd count", topology: gputypes.PrimitiveTopologyTriangleList, vertices: 1000, draw: 1000 - 3*37, instances: 1},
	}
	oldWorkers, oldMin := vertexShadeWorkers, minWorkerVertices
	defer func() { vertexShadeWorkers, minWorkerVertices = oldWorkers, oldMin }()

	for _, sc := range scenes {
		t.Run(sc.name, func(t *testing.T) {
			vertexShadeWorkers = func() int { return 1 }
			want := drawVertexBandsScene(t, sc)
			if bytes.Count(want, []byte{0, 0, 0, 255}) == len(want)/4 {
				t.Fatal("the serial draw left the target clear")
			}
			for _, workers := range []int{2, 3, 4, 7} {
				vertexShadeWorkers, minWorkerVertices = func() int { return workers }, 1
				if got := drawVertexBandsScene(t, sc); !bytes.Equal(got, want) {
					t.Errorf("%d workers: pixels differ from the serial draw in %d bytes", workers, countDiff(got, want))
				}
			}
		})
	}
}

// drawVertexBandsScene draws sc into a 160x120 target and returns its bytes.
func drawVertexBandsScene(t *testing.T, sc vertexBandsScene) []byte {
	t.Helper()
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()

	const stride = 4*2 + 4*4 + 4 // p, c, k
	vb := make([]byte, stride*sc.vertices)
	for i := range sc.vertices {
		tri := i / 3
		x := float32(tri%20)/10 - 1 + float32(i%3)*0.06
		y := float32(tri/20%20)/10 - 1 + float32((i+1)%3)*0.07
		o := i * stride
		for j, f := range []float32{x, y, float32(i%11) / 11, float32(i%5) / 5, float32(tri%9) / 9, 1} {
			binary.LittleEndian.PutUint32(vb[o+uint32(j)*4:], math.Float32bits(f))
		}
		binary.LittleEndian.PutUint32(vb[o+24:], i*40503)
	}
	inst := make([]byte, 8*sc.instances)
	for i := range sc.instances {
		binary.LittleEndian.PutUint32(inst[i*8:], math.Float32bits(float32(i)*0.05))
		binary.LittleEndian.PutUint32(inst[i*8+4:], math.Float32bits(-float32(i)*0.03))
	}
	vbuf := newFilledBuffer(t, dev, vb)
	ibuf := newFilledBuffer(t, dev, inst)
	var idxBuf *Buffer
	if sc.indexed {
		idx := make([]byte, 2*sc.draw)
		for i := range sc.draw {
			v := uint16((i + i/5) % sc.vertices)
			if i%23 == 22 {
				v = 0xFFFF // primitive restart
			}
			binary.LittleEndian.PutUint16(idx[2*i:], v)
		}
		idxBuf = newFilledBuffer(t, dev, idx)
	}

	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: vertexBandsWGSL}})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	// Blended, so a primitive drawn twice or in another order shows.
	blend := &gputypes.BlendState{
		Color: gputypes.BlendComponent{Operation: gputypes.BlendOperationAdd, SrcFactor: gputypes.BlendFactorSrcAlpha, DstFactor: gputypes.BlendFactorOneMinusSrcAlpha},
		Alpha: gputypes.BlendComponent{Operation: gputypes.BlendOperationAdd, SrcFactor: gputypes.BlendFactorOne, DstFactor: gputypes.BlendFactorOneMinusSrcAlpha},
	}
	primitive := gputypes.PrimitiveState{Topology: sc.topology, CullMode: gputypes.CullModeNone}
	if sc.indexed {
		// Culled, so a strip restarted at the wrong vertex (its triangles'
		// winding flipped) shows.
		primitive.CullMode = gputypes.CullModeBack
		format := gputypes.IndexFormatUint16
		primitive.StripIndexFormat = &format
	}
	pipeline, err := dev.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
		Vertex: hal.VertexState{Module: sm, EntryPoint: "vs_main", Buffers: []gputypes.VertexBufferLayout{
			{ArrayStride: stride, StepMode: gputypes.VertexStepModeVertex, Attributes: []gputypes.VertexAttribute{
				{Format: gputypes.VertexFormatFloat32x2, Offset: 0, ShaderLocation: 0},
				{Format: gputypes.VertexFormatFloat32x4, Offset: 8, ShaderLocation: 1},
				{Format: gputypes.VertexFormatUint32, Offset: 24, ShaderLocation: 2},
			}},
			{ArrayStride: 8, StepMode: gputypes.VertexStepModeInstance, Attributes: []gputypes.VertexAttribute{
				{Format: gputypes.VertexFormatFloat32x2, Offset: 0, ShaderLocation: 3},
			}},
		}},
		Primitive: primitive,
		Fragment: &hal.FragmentState{Module: sm, EntryPoint: "fs_main",
			Targets: []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll, Blend: blend}}},
	})
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}
	dst, dstView := newShaderTexture(t, dev, 160, 120, gputypes.TextureFormatRGBA8Unorm, [4]byte{})

	enc, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	pass := enc.BeginRenderPass(&hal.RenderPassDescriptor{ColorAttachments: []hal.RenderPassColorAttachment{{
		View: dstView, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore, ClearValue: gputypes.Color{A: 1},
	}}})
	pass.SetPipeline(pipeline)
	pass.SetVertexBuffer(0, vbuf, 0)
	pass.SetVertexBuffer(1, ibuf, 0)
	if sc.indexed {
		pass.SetIndexBuffer(idxBuf, gputypes.IndexFormatUint16, 0)
		pass.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: sc.draw, InstanceCount: sc.instances})
	} else {
		pass.Draw(gputypes.DrawArgs{VertexCount: sc.draw, InstanceCount: sc.instances})
	}
	pass.End()
	submit(t, enc)
	return dst.(*Texture).GetData()
}
