//go:build !(js && wasm)

package vulkan

import (
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

func TestLatencyReportAfter(t *testing.T) {
	timings := []vk.LatencyTimingsFrameReportNV{
		{PresentID: 9}, // the GPU is still busy with it
		{PresentID: 7, InputSampleTimeUs: 100, GpuRenderStartTimeUs: 150, GpuRenderEndTimeUs: 400},
		{PresentID: 5, GpuRenderEndTimeUs: 200},
		{PresentID: 6, GpuRenderEndTimeUs: 300},
	}
	for after, want := range map[uint64]uint64{0: 5, 5: 6, 6: 7, 7: 0} {
		if r, ok := latencyReportAfter(timings, after); r.Frame != want || ok != (want != 0) {
			t.Errorf("after %d: frame %d, %v, want %d", after, r.Frame, ok, want)
		}
	}
	r, _ := latencyReportAfter(timings, 6)
	if r.InputSample != 100*time.Microsecond || r.GPUStart != 150*time.Microsecond || r.GPUEnd != 400*time.Microsecond {
		t.Errorf("times %+v", r)
	}
}

func TestLatencyWithoutFeature(t *testing.T) {
	s := &Surface{device: &Device{}}
	if err := s.SetLatencyMode(hal.LatencyMode{Track: true}); !errors.Is(err, hal.ErrLatencyUnsupported) {
		t.Errorf("mode on a device without the feature: %v", err)
	}
	if err := s.SetLatencyMode(hal.LatencyMode{MinInterval: -1}); err == nil {
		t.Error("a negative interval")
	}
	if err := s.SetLatencyMode(hal.LatencyMode{}); err != nil {
		t.Error(err)
	}
	if frame, err := s.BeginLatencyFrame(); frame != 0 || err != nil {
		t.Errorf("frame %d, %v without a mode", frame, err)
	}
	s.MarkLatency(hal.LatencySimulationStart)
	if _, ok := s.LatencyReport(0); ok {
		t.Error("a report without a mode")
	}
}

// A generated picture has no number, and the frame after it keeps its own when
// the next one begins before the present.
func TestLatencyFrameOfImage(t *testing.T) {
	s := &Surface{}
	sc := &Swapchain{surface: s, latency: true}
	s.latency.frame.Store(4)
	s.latency.extra.Store(true)
	sc.noteLatencyImage()
	if id := sc.latencyPresentID(); id != 0 || s.latency.acquired.Load() != 0 {
		t.Errorf("the extra picture is presented as frame %d", id)
	}
	s.latency.extra.Store(false)
	sc.noteLatencyImage()
	s.latency.frame.Store(5)
	if id := sc.latencyPresentID(); id != 4 || s.latency.acquired.Load() != 4 {
		t.Errorf("frame 4 is presented as %d", id)
	}
	if id := sc.latencyPresentID(); id != 0 {
		t.Errorf("the same number again: %d", id)
	}
}

func TestSealTexture(t *testing.T) {
	device, destroyInstance := openFirstDevice(t)
	defer destroyInstance()
	defer device.Destroy()
	d := device.(*Device)
	q := d.queue
	sc := &Swapchain{device: d, imageAcquired: true, presentPools: make([]presentSemaphorePool, 1),
		acquireSemaphores: make([]vk.Semaphore, 1), acquireFenceValues: make([]uint64, 1)}
	s := &Surface{device: d, swapchain: sc}
	sc.surface = s
	defer func() {
		_ = device.WaitIdle()
		for _, sem := range sc.presentPools[0].semaphores {
			vkDestroySemaphore(d, sem, nil)
		}
		s.swapchain, s.device = nil, nil
	}()
	submit := func() {
		t.Helper()
		enc, err := device.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
		if err != nil {
			t.Fatal(err)
		}
		if err := enc.BeginEncoding(""); err != nil {
			t.Fatal(err)
		}
		commands, err := enc.EndEncoding()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := q.Submit([]hal.CommandBuffer{commands}); err != nil {
			t.Fatal(err)
		}
		if err := device.WaitIdle(); err != nil {
			t.Fatal(err)
		}
		device.FreeCommandBuffer(commands)
	}
	q.activateSwapchain(sc)
	sc.acquireUsed = true // no semaphore to wait for
	submit()
	if n := len(sc.presentWaitSemaphores()); n != 1 {
		t.Fatalf("the present waits for %d submissions, want 1", n)
	}
	s.SealTexture()
	submit()
	q.SetSwapchainSuppressed(true)
	q.SetSwapchainSuppressed(false)
	submit()
	if n := len(sc.presentWaitSemaphores()); n != 1 {
		t.Errorf("after the seal the present waits for %d submissions, want 1", n)
	}
	if !sc.sealed || !sc.acquireUsed || sc.broken {
		t.Errorf("sealed %v, acquire used %v, broken %v", sc.sealed, sc.acquireUsed, sc.broken)
	}
	q.deactivateSwapchain(sc)
	if sc.sealed {
		t.Error("still sealed after the present")
	}

	// Without a submission the present has to submit by itself.
	sc.acquireUsed = false
	q.activateSwapchain(sc)
	s.SealTexture()
	if sc.sealed || len(q.activeSwapchains) != 1 {
		t.Error("an image without work was sealed")
	}
	q.deactivateSwapchain(sc)
}

// The driver may not get a call on a swapchain while another goroutine
// acquires from it or presents it, not even one that only reads.
func TestLatencyCallsWaitForPresent(t *testing.T) {
	s, driver := newFakeAcquireSurface(t)
	sc := s.swapchain
	sc.surface, sc.latency = s, true
	s.latency.frame.Store(1)
	var inside atomic.Bool
	var calls, overlaps atomic.Int32
	entered := make(chan struct{})
	slow := func() uintptr {
		inside.Store(true)
		entered <- struct{}{}
		time.Sleep(30 * time.Millisecond)
		inside.Store(false)
		return 0
	}
	quick := func(_, _, _ uintptr) uintptr {
		calls.Add(1)
		if inside.Load() {
			overlaps.Add(1)
		}
		return 0
	}
	driver.set(t, s.device.cmds, "acquireNextImageKHR", func(_, _, _, _, _, _ uintptr) uintptr { return slow() })
	driver.set(t, s.device.cmds, "queuePresentKHR", func(_, _ uintptr) uintptr { return slow() })
	for _, name := range []string{"setLatencyMarkerNV", "getLatencyTimingsNV", "setLatencySleepModeNV"} {
		driver.set(t, s.device.cmds, name, quick)
	}
	during := func(call func() error) {
		t.Helper()
		done := make(chan error)
		go func() { done <- call() }()
		<-entered
		s.MarkLatency(hal.LatencySimulationStart)
		s.LatencyReport(0)
		if err := sc.setLatencyMode(hal.LatencyMode{Track: true}); err != nil {
			t.Error(err)
		}
		if err := <-done; err != nil {
			t.Error(err)
		}
	}
	during(func() error { _, err := s.AcquireTexture(nil); return err })
	sc.acquireUsed, sc.sealed = true, true
	sc.imageLayouts[0] = vk.ImageLayoutPresentSrcKhr
	sc.presentPools[0] = presentSemaphorePool{semaphores: []vk.Semaphore{31}, used: 1}
	during(func() error { return sc.present(s.device.queue, nil) })
	if calls.Load() < 6 || overlaps.Load() != 0 {
		t.Errorf("%d of %d calls came during an acquire or a present", overlaps.Load(), calls.Load())
	}
}
