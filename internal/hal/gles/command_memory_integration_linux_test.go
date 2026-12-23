// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build integration && linux && !(js && wasm)

package gles

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// TestReusedCommandMemoryRendersTheSame draws a grid of quads, each with its
// own dynamic uniform offset, on a real GL context. Every frame is drawn by a
// new encoder and by one whose command memory earlier frames used, and both
// must give the same pixels.
func TestReusedCommandMemoryRendersTheSame(t *testing.T) {
	inst, err := Backend{}.CreateInstance(nil)
	if err != nil {
		t.Skipf("no EGL: %v", err)
	}
	t.Cleanup(inst.Destroy)
	adapters := inst.EnumerateAdapters(nil)
	if len(adapters) == 0 {
		t.Skip("no adapter from the instance context")
	}
	adapter, ok := adapters[0].Adapter.(*Adapter)
	if !ok || adapter.ctx == nil {
		t.Skip("no instance context (Wayland, or EGL without a surfaceless or pbuffer path)")
	}
	open, err := adapter.Open(gputypes.Features(0), gputypes.Limits{})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	dev, queue := open.Device, open.Queue
	t.Logf("GL version %q", adapter.caps.Version)

	const (
		size, grid  = 64, 8 // 8x8 quads of 8x8 pixels
		draws       = grid * grid
		stride      = 256
		bytesPerRow = size * 4
	)
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	buffer := func(size uint64, usage gputypes.BufferUsage) hal.Buffer {
		b, err := dev.CreateBuffer(&hal.BufferDescriptor{Size: size, Usage: usage})
		must(err)
		t.Cleanup(func() { dev.DestroyBuffer(b) })
		return b
	}
	vertices := buffer(4*8, gputypes.BufferUsageVertex|gputypes.BufferUsageCopyDst)
	indices := buffer(12, gputypes.BufferUsageIndex|gputypes.BufferUsageCopyDst)
	uniforms := buffer(draws*stride, gputypes.BufferUsageUniform|gputypes.BufferUsageCopyDst)
	staging := buffer(bytesPerRow*size, gputypes.BufferUsageCopyDst|gputypes.BufferUsageMapRead)
	floats := func(values ...float32) []byte {
		var b []byte
		for _, v := range values {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
		}
		return b
	}
	must(queue.WriteBuffer(vertices, 0, floats(0, 0, 1, 0, 0, 1, 1, 1)))
	must(queue.WriteBuffer(indices, 0, []byte{0, 0, 1, 0, 2, 0, 2, 0, 1, 0, 3, 0}))
	for i := range draws {
		x, y := float32(i%grid), float32(i/grid)
		must(queue.WriteBuffer(uniforms, uint64(i)*stride, floats(x/4-1, y/4-1, 0.25, 0, x/8, y/8, float32(i)/draws, 1)))
	}

	module, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: `
struct Quad { rect: vec4<f32>, color: vec4<f32> }
@group(0) @binding(0) var<uniform> quad: Quad;
@vertex fn vs(@location(0) corner: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(quad.rect.xy + corner * quad.rect.z, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return quad.color; }`}})
	must(err)
	bgl, err := dev.CreateBindGroupLayout(&hal.BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{{
		Visibility: gputypes.ShaderStageVertex | gputypes.ShaderStageFragment,
		Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform, HasDynamicOffset: true},
	}}})
	must(err)
	group, err := dev.CreateBindGroup(&hal.BindGroupDescriptor{Layout: bgl, Entries: []gputypes.BindGroupEntry{{
		Resource: gputypes.BufferBinding{Buffer: uniforms.NativeHandle(), Size: 32},
	}}})
	must(err)
	layout, err := dev.CreatePipelineLayout(&hal.PipelineLayoutDescriptor{BindGroupLayouts: []hal.BindGroupLayout{bgl}})
	must(err)
	pipeline, err := dev.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
		Layout: layout,
		Vertex: hal.VertexState{Module: module, EntryPoint: "vs", Buffers: []gputypes.VertexBufferLayout{{
			ArrayStride: 8, StepMode: gputypes.VertexStepModeVertex,
			Attributes: []gputypes.VertexAttribute{{Format: gputypes.VertexFormatFloat32x2}},
		}}},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
		Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
		Fragment: &hal.FragmentState{Module: module, EntryPoint: "fs", Targets: []gputypes.ColorTargetState{{
			Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll,
		}}},
	})
	must(err)
	target, err := dev.CreateTexture(&hal.TextureDescriptor{
		Size: hal.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
		Dimension: gputypes.TextureDimension2D, Format: gputypes.TextureFormatRGBA8Unorm,
		Usage: gputypes.TextureUsageRenderAttachment | gputypes.TextureUsageCopySrc,
	})
	must(err)
	t.Cleanup(func() { dev.DestroyTexture(target) })
	view, err := dev.CreateTextureView(target, nil)
	must(err)

	// draw renders the quads from first on and returns the pixels.
	draw := func(enc hal.CommandEncoder, first int) []byte {
		t.Helper()
		must(enc.BeginEncoding("quads"))
		pass := enc.BeginRenderPass(&hal.RenderPassDescriptor{ColorAttachments: []hal.RenderPassColorAttachment{{
			View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore, ClearValue: gputypes.Color{A: 1},
		}}})
		pass.SetPipeline(pipeline)
		pass.SetVertexBuffer(0, vertices, 0)
		pass.SetIndexBuffer(indices, gputypes.IndexFormatUint16, 0)
		offsets := []uint32{0}
		for i := first; i < draws; i++ {
			offsets[0] = uint32(i) * stride
			pass.SetBindGroup(0, group, offsets)
			pass.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 6, InstanceCount: 1})
		}
		pass.End()
		enc.CopyTextureToBuffer(target, staging, []hal.BufferTextureCopy{{
			TextureBase:  hal.ImageCopyTexture{Texture: target, Aspect: gputypes.TextureAspectAll},
			BufferLayout: hal.ImageDataLayout{BytesPerRow: bytesPerRow, RowsPerImage: size},
			Size:         hal.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1},
		}})
		cb, err := enc.EndEncoding()
		must(err)
		_, err = queue.Submit([]hal.CommandBuffer{cb})
		must(err)
		must(dev.WaitIdle())
		enc.ResetAll([]hal.CommandBuffer{cb})
		m, err := dev.MapBuffer(staging, 0, bytesPerRow*size)
		must(err)
		pixels := bytes.Clone(unsafe.Slice((*byte)(m.Ptr), bytesPerRow*size))
		must(dev.UnmapBuffer(staging))
		return pixels
	}

	reused, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
	must(err)
	for frame := range 6 {
		first := frame * 7 // fewer quads each frame, so old commands would show
		fresh, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
		must(err)
		want := draw(fresh, first)
		colors := map[[4]byte]bool{}
		for i := 0; i < len(want); i += 4 {
			colors[[4]byte(want[i:])] = true
		}
		// One color per quad, and the clear color once quads are left out.
		if n := draws - first; len(colors) < n || len(colors) > n+1 {
			t.Fatalf("frame %d: %d colors for %d quads", frame, len(colors), n)
		}
		if !bytes.Equal(draw(reused, first), want) {
			t.Fatalf("frame %d: the reused encoder rendered other pixels", frame)
		}
	}
}
