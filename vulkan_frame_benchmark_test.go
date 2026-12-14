//go:build integration && !darwin && !rust && !(js && wasm)

package wgpu_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	_ "github.com/gogpu/wgpu/internal/hal/vulkan"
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
// each. Waiting for the GPU is outside the timer.
//
//	go test -tags integration -run '^$' -bench VulkanFrame -benchmem -count 6 .
func BenchmarkVulkanFrame(b *testing.B) {
	b.Run("Draws10000", func(b *testing.B) { benchmarkVulkanFrame(b, 1, 10000) })
	b.Run("Passes1000", func(b *testing.B) { benchmarkVulkanFrame(b, 1000, 1) })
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
