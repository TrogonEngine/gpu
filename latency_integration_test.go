//go:build integration && linux

package wgpu_test

import (
	"os"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
	gw "github.com/trogonengine/gpu"
)

// The GPU takes much longer to draw this than the CPU to submit it.
const latencyWGSL = `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
	var v = at.xy / 640.0;
	for (var i = 0u; i < 6000u; i++) { v = fract(v.yx * 1.7 + sin(v)); }
	return vec4(v, 0.5, 1.0);
}`

// openWindow maps an X11 window and returns its display and its handle, or
// zeros without a display. The NVIDIA driver, the only one with this feature,
// does not draw to VK_EXT_headless_surface.
func openWindow(t *testing.T) (display, window uintptr) {
	t.Helper()
	lib, err := ffi.LoadLibrary("libX11.so.6")
	if err != nil {
		return 0, 0
	}
	call := func(name string, args ...uintptr) uintptr {
		fn, err := ffi.GetSymbol(lib, name)
		if err != nil {
			t.Fatal(err)
		}
		// Each argument has a register of its own, so its width does not matter.
		kinds, values := make([]*types.TypeDescriptor, len(args)), make([]unsafe.Pointer, len(args))
		for i := range args {
			kinds[i], values[i] = types.UInt64TypeDescriptor, unsafe.Pointer(&args[i])
		}
		var cif types.CallInterface
		if err := ffi.PrepareCallInterface(&cif, types.DefaultCall, types.UInt64TypeDescriptor, kinds); err != nil {
			t.Fatal(err)
		}
		var result uintptr
		if _, err := ffi.CallFunction(&cif, fn, unsafe.Pointer(&result), values); err != nil {
			t.Fatal(err)
		}
		return result
	}
	call("XInitThreads")
	if display = call("XOpenDisplay", 0); display == 0 {
		return 0, 0
	}
	window = call("XCreateSimpleWindow", display, call("XDefaultRootWindow", display), 0, 0, 640, 360, 0, 0, 0)
	call("XMapWindow", display, window)
	call("XSync", display, 0)
	t.Cleanup(func() { call("XCloseDisplay", display) })
	return display, window
}

// TestLowLatencyPacing draws frames that pile up in front of the GPU. It fails
// when the driver does not number them, when their times make no sense, and
// when the low latency mode does not shorten the time from input to picture.
// The test measures that time itself, too, by watching the submissions finish.
func TestLowLatencyPacing(t *testing.T) {
	display, window := openWindow(t)
	if display == 0 {
		t.Skip("no X11 display")
	}
	failOnValidation(t)
	instance := must(gw.CreateInstance(&gw.InstanceDescriptor{Backends: gw.BackendsVulkan, Flags: gputypes.InstanceFlagsDebug}))(t)
	surface := must(instance.CreateSurfaceUnsafe(gw.SurfaceTargetFromXlibWindow(display, window)))(t)
	adapter := must(instance.RequestAdapter(&gw.RequestAdapterOptions{
		PowerPreference: gputypes.PowerPreferenceHighPerformance, CompatibleSurface: surface,
	}))(t)
	if !adapter.Features().Contains(gw.FeatureLowLatency) {
		if os.Getenv("TROGON_VULKAN") != "" {
			t.Fatalf("%s has no low latency mode", adapter.Info().Name)
		}
		t.Skipf("%s has no low latency mode", adapter.Info().Name)
	}
	var want gputypes.Features
	want.Insert(gw.FeatureLowLatency)
	device := must(adapter.RequestDevice(&gw.DeviceDescriptor{RequiredFeatures: want, RequiredLimits: adapter.Limits()}))(t)
	config := &gw.SurfaceConfiguration{
		Width: 640, Height: 360, Format: gputypes.TextureFormatBGRA8Unorm, Usage: gputypes.TextureUsageRenderAttachment,
		PresentMode: gputypes.PresentModeImmediate, AlphaMode: gputypes.CompositeAlphaModeOpaque,
	}
	if err := surface.Configure(device, config); err != nil {
		t.Fatal(err)
	}
	module := must(device.CreateShaderModule(&gw.ShaderModuleDescriptor{WGSL: latencyWGSL}))(t)
	layout := must(device.CreatePipelineLayout(&gw.PipelineLayoutDescriptor{}))(t)
	pipeline := must(device.CreateRenderPipeline(&gw.RenderPipelineDescriptor{
		Layout: layout, Vertex: gw.VertexState{Module: module, EntryPoint: "vs"},
		Fragment: &gw.FragmentState{Module: module, EntryPoint: "fs", Targets: []gputypes.ColorTargetState{
			{Format: config.Format, WriteMask: gputypes.ColorWriteMaskAll},
		}},
	}))(t)
	draw := func(view *gw.TextureView, vertices uint32) uint64 {
		encoder, err := device.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatal(err)
		}
		pass, err := encoder.BeginRenderPass(&gw.RenderPassDescriptor{ColorAttachments: []gw.RenderPassColorAttachment{
			{View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore},
		}})
		if err != nil {
			t.Fatal(err)
		}
		pass.SetPipeline(pipeline)
		pass.Draw(gputypes.DrawArgs{VertexCount: vertices, InstanceCount: 1})
		if err := pass.End(); err != nil {
			t.Fatal(err)
		}
		commands, err := encoder.Finish()
		if err != nil {
			t.Fatal(err)
		}
		index, err := device.Queue().Submit(commands)
		if err != nil {
			t.Fatal(err)
		}
		return index
	}

	var last, reported uint64
	type times struct{ reported, watched, frame time.Duration }
	// Between two frames it can show a picture that is no frame, and it then
	// presents the frame from another goroutine while the next one begins.
	run := func(mode gw.LatencyMode, extra bool) times {
		t.Helper()
		if err := surface.SetLatencyMode(mode); err != nil {
			t.Fatal(err)
		}
		const frames, warm = 160, 100
		var sum, watched time.Duration
		var watchers sync.WaitGroup
		var mu sync.Mutex
		count := 0
		var start time.Time
		present := func(image *gw.SurfaceTexture) {
			if err := surface.Present(image); err != nil {
				t.Error(err)
			}
		}
		var presenting sync.WaitGroup
		for i := range frames {
			if i == warm {
				start = time.Now()
			}
			frame, err := surface.BeginLatencyFrame()
			if err != nil {
				t.Fatal(err)
			}
			if frame != last+1 {
				t.Fatalf("frame %d follows %d", frame, last)
			}
			if again, err := surface.BeginLatencyFrame(); again != frame || err != nil {
				t.Fatalf("frame %d began again as %d, %v", frame, again, err)
			}
			last = frame
			input := time.Now()
			surface.MarkLatency(gw.LatencySimulationStart)
			surface.MarkLatency(gw.LatencyInputSample)
			surface.MarkLatency(gw.LatencySimulationEnd)
			surface.MarkLatency(gw.LatencyRenderStart)
			acquire := func() (*gw.SurfaceTexture, *gw.TextureView) {
				image, _, err := surface.GetCurrentTexture()
				if err != nil {
					t.Fatal(err)
				}
				view, err := image.CreateView(nil)
				if err != nil {
					t.Fatal(err)
				}
				return image, view
			}
			presenting.Wait()
			if extra {
				surface.MarkLatency(gw.LatencyExtraStart)
				image, view := acquire()
				draw(view, 0)
				present(image)
				view.Release()
				surface.MarkLatency(gw.LatencyExtraEnd)
			}
			image, view := acquire()
			index := draw(view, 3)
			view.Release()
			surface.MarkLatency(gw.LatencyRenderEnd)
			if extra {
				surface.SealTexture()
				presenting.Add(1)
				go func() {
					defer presenting.Done()
					time.Sleep(time.Millisecond)
					present(image)
				}()
			} else {
				present(image)
			}
			if i >= warm {
				watchers.Add(1)
				go func() {
					defer watchers.Done()
					for device.Queue().Poll() < index {
						time.Sleep(50 * time.Microsecond)
					}
					took := time.Since(input)
					mu.Lock()
					watched += took
					mu.Unlock()
				}()
			}
			for {
				r, ok := surface.LatencyReport(reported)
				if !ok {
					break
				}
				if r.Frame <= reported || r.Frame > frame {
					t.Fatalf("report of frame %d after %d, now at %d", r.Frame, reported, frame)
				}
				reported = r.Frame
				if r.Frame+frames-warm <= last || i < warm {
					continue
				}
				// Seen on a busy machine: marks set one right after the other are
				// reported a few microseconds in the wrong order.
				const slack = 100 * time.Microsecond
				if r.InputSample < r.SimulationStart-slack || r.SimulationEnd < r.InputSample-slack || r.RenderStart < r.SimulationEnd-slack ||
					r.RenderEnd < r.RenderStart || r.PresentStart < r.RenderEnd || r.PresentEnd < r.PresentStart ||
					r.GPUEnd <= r.GPUStart || r.GPUEnd <= r.RenderStart {
					t.Errorf("times out of order: %+v", r)
				}
				sum += r.Latency()
				count++
			}
		}
		took := time.Since(start) / (frames - warm)
		watchers.Wait()
		presenting.Wait()
		if count < 20 {
			t.Fatalf("%d reports in %d frames", count, frames-warm)
		}
		out := times{sum / time.Duration(count), watched / (frames - warm), took}
		t.Logf("%+v, extra pictures %v: %+v", mode, extra, out)
		return out
	}

	queued := run(gw.LatencyMode{Track: true}, false)
	paced := run(gw.LatencyMode{LowLatency: true}, false)
	if paced.watched > queued.watched*3/4 || paced.reported > queued.reported*3/4 {
		t.Errorf("the low latency mode does not lower the latency")
	}
	if limited := run(gw.LatencyMode{LowLatency: true, MinInterval: 25 * time.Millisecond}, false); limited.frame < 24*time.Millisecond {
		t.Errorf("frames limited to 25ms took %v", limited.frame)
	}

	// A busy machine wakes the presenting goroutine late, so one good run of
	// three is enough.
	for try := 1; ; try++ {
		pairs := run(gw.LatencyMode{LowLatency: true}, true)
		if pairs.watched <= queued.watched*3/4 && pairs.frame <= paced.frame*3/2 {
			break
		}
		if try == 3 {
			t.Errorf("with a picture between the frames: %+v", pairs)
			break
		}
	}

	// The mode outlives the swapchain.
	config.PresentMode = gputypes.PresentModeFifo
	if err := surface.Configure(device, config); err != nil {
		t.Fatal(err)
	}
	run(gw.LatencyMode{LowLatency: true}, false)

	if err := surface.SetLatencyMode(gw.LatencyMode{}); err != nil {
		t.Fatal(err)
	}
	if frame, err := surface.BeginLatencyFrame(); frame != 0 || err != nil {
		t.Errorf("frame %d, %v after the mode was turned off", frame, err)
	}
	if _, ok := surface.LatencyReport(0); ok {
		t.Error("a report after the mode was turned off")
	}
}
