//go:build integration && !darwin && !(js && wasm)

package wgpu_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
	_ "github.com/trogonengine/gpu/internal/hal/vulkan"
)

const vulkanFrameBenchmarkShader = `
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 0.02 - 0.01;
    let y = f32(i >> 1u) * 0.02 - 0.01;
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.5, 0.25, 1.0);
}
`

// BenchmarkVulkanFrame measures the CPU time to record and submit one frame on
// the Vulkan backend: 10,000 draws in one pass, and 1,000 passes of one draw
// each; and 10,000 dispatches in one compute pass, all on one buffer or
// taking turns on 16 buffers, and 1,000 compute passes of one dispatch each.
// Waiting for the GPU is outside the timer.
//
//	go test -tags integration -run '^$' -bench VulkanFrame -benchmem -count 6 .
func BenchmarkVulkanFrame(b *testing.B) {
	b.Run("Draws10000", func(b *testing.B) { benchmarkVulkanFrame(b, 1, 10000) })
	b.Run("Passes1000", func(b *testing.B) { benchmarkVulkanFrame(b, 1000, 1) })
	b.Run("Dispatches10000", func(b *testing.B) { benchmarkVulkanCompute(b, 1, 10000, 1) })
	b.Run("Dispatches10000Buffers16", func(b *testing.B) { benchmarkVulkanCompute(b, 1, 10000, 16) })
	b.Run("ComputePasses1000", func(b *testing.B) { benchmarkVulkanCompute(b, 1000, 1, 1) })
}

const vulkanComputeBenchmarkShader = `
@group(0) @binding(0) var<storage, read_write> data: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {
    data[i] = data[i] + 1u;
}
`

// benchmarkVulkanCompute is benchmarkVulkanFrame for compute: passes compute
// passes of dispatchesPerPass dispatches each, all with one read-write
// storage binding. The dispatches of a pass take turns on the given number of
// buffers:
// one that writes a buffer the one before it did not touch needs no barrier.
func benchmarkVulkanCompute(b *testing.B, passes, dispatchesPerPass, buffers int) {
	device := newVulkanBenchmarkDevice(b)
	queue := device.Queue()

	module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: vulkanComputeBenchmarkShader})
	if err != nil {
		b.Fatal(err)
	}
	defer module.Release()
	bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding: 0, Visibility: wgpu.ShaderStageCompute,
			Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
		}},
	})
	if err != nil {
		b.Fatal(err)
	}
	defer bgl.Release()
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{BindGroupLayouts: []*wgpu.BindGroupLayout{bgl}})
	if err != nil {
		b.Fatal(err)
	}
	defer layout.Release()
	pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{Layout: layout, Module: module, EntryPoint: "main"})
	if err != nil {
		b.Fatal(err)
	}
	defer pipeline.Release()
	groups := make([]*wgpu.BindGroup, buffers)
	for i := range groups {
		buffer, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 256, Usage: wgpu.BufferUsageStorage})
		if err != nil {
			b.Fatal(err)
		}
		defer buffer.Release()
		group, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{
			Layout:  bgl,
			Entries: []wgpu.BindGroupEntry{{Binding: 0, Buffer: buffer, Size: 256}},
		})
		if err != nil {
			b.Fatal(err)
		}
		defer group.Release()
		groups[i] = group
	}

	frame := func() {
		encoder, err := device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{})
		if err != nil {
			b.Fatal(err)
		}
		for range passes {
			pass, err := encoder.BeginComputePass(nil)
			if err != nil {
				b.Fatal(err)
			}
			pass.SetPipeline(pipeline)
			pass.SetBindGroup(0, groups[0], nil)
			for d := range dispatchesPerPass {
				if buffers > 1 {
					pass.SetBindGroup(0, groups[d%buffers], nil)
				}
				pass.Dispatch(1, 1, 1)
			}
			if err := pass.End(); err != nil {
				b.Fatal(err)
			}
		}
		commands, err := encoder.Finish()
		if err != nil {
			b.Fatal(err)
		}
		if _, err := queue.Submit(commands); err != nil {
			b.Fatal(err)
		}
	}
	runVulkanFrames(b, device, frame)
}

// runVulkanFrames times frame, with waiting for the GPU outside the timer,
// after 20 untimed frames.
func runVulkanFrames(b *testing.B, device *wgpu.Device, frame func()) {
	wait := func() {
		if err := device.WaitIdle(); err != nil {
			b.Fatal(err)
		}
	}
	for range 20 {
		frame()
		wait()
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		frame()
		b.StopTimer()
		wait()
		b.StartTimer()
	}
}

func benchmarkVulkanFrame(b *testing.B, passes, drawsPerPass int) {
	device := newVulkanBenchmarkDevice(b)
	queue := device.Queue()

	module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: vulkanFrameBenchmarkShader})
	if err != nil {
		b.Fatal(err)
	}
	defer module.Release()
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{})
	if err != nil {
		b.Fatal(err)
	}
	defer layout.Release()
	pipeline, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Layout: layout,
		Vertex: wgpu.VertexState{Module: module, EntryPoint: "vs_main"},
		Fragment: &wgpu.FragmentState{
			Module:     module,
			EntryPoint: "fs_main",
			Targets:    []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}},
		},
	})
	if err != nil {
		b.Fatal(err)
	}
	defer pipeline.Release()

	target, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Size:          wgpu.Extent3D{Width: 64, Height: 64, DepthOrArrayLayers: 1},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     gputypes.TextureDimension2D,
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         gputypes.TextureUsageRenderAttachment,
	})
	if err != nil {
		b.Fatal(err)
	}
	defer target.Release()
	view, err := device.CreateTextureView(target, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer view.Release()

	frame := func() {
		encoder, err := device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{})
		if err != nil {
			b.Fatal(err)
		}
		for p := range passes {
			load := gputypes.LoadOpLoad
			if p == 0 {
				load = gputypes.LoadOpClear
			}
			pass, err := encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
				ColorAttachments: []wgpu.RenderPassColorAttachment{{
					View: view, LoadOp: load, StoreOp: gputypes.StoreOpStore,
				}},
			})
			if err != nil {
				b.Fatal(err)
			}
			pass.SetPipeline(pipeline)
			for range drawsPerPass {
				pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
			}
			if err := pass.End(); err != nil {
				b.Fatal(err)
			}
		}
		commands, err := encoder.Finish()
		if err != nil {
			b.Fatal(err)
		}
		if _, err := queue.Submit(commands); err != nil {
			b.Fatal(err)
		}
	}
	runVulkanFrames(b, device, frame)
}

func newVulkanBenchmarkDevice(b *testing.B) *wgpu.Device {
	b.Helper()
	instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: wgpu.BackendsVulkan})
	if err != nil {
		b.Skipf("CreateInstance: %v", err)
	}
	b.Cleanup(instance.Release)
	adapter, err := instance.RequestAdapter(&wgpu.RequestAdapterOptions{
		PowerPreference: gputypes.PowerPreferenceHighPerformance,
	})
	if err != nil {
		b.Skipf("RequestAdapter: %v", err)
	}
	b.Cleanup(adapter.Release)
	if got := adapter.Info().Backend; got != gputypes.BackendVulkan {
		b.Skipf("adapter backend is %v, want Vulkan", got)
	}
	device, err := adapter.RequestDevice(&wgpu.DeviceDescriptor{Label: "vulkan-frame-benchmark"})
	if err != nil {
		b.Skipf("RequestDevice: %v", err)
	}
	b.Cleanup(device.Release)
	return device
}
