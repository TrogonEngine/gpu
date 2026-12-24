//go:build !(js && wasm)

package vulkan

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// nativefeature.LowLatency is VK_NV_low_latency2, the Vulkan form of NVIDIA
// Reflex. The driver knows how long the frames in its queue still take. It
// signals a semaphore when the application should begin the next one, so that
// the frame reads its input as late as it can and does not wait in the queue.
//
// The driver tells frames apart by the number in the markers, and gives a
// submission to the frame whose present follows it. That holds as long as one
// frame is recorded at a time, so submissions need no number of their own.

const (
	extLowLatency2 = "VK_NV_low_latency2"
	extPresentID   = "VK_KHR_present_id"
	// Version 2 changed how vkGetLatencyTimingsNV returns its reports.
	lowLatency2Version = 2

	// latencySleepLimit is how long a frame waits for the driver at most, on
	// top of the interval that the application asked for. A driver that never
	// signals must not stop the application.
	latencySleepLimit = 500 * time.Millisecond
	latencyReports    = 64
)

// queryLowLatency reports whether the device has the extension and what it
// depends on.
func (i *Instance) queryLowLatency(device vk.PhysicalDevice, s *extendedFeatureSupport) bool {
	if s.apiVersion < vkMakeVersion(1, 2, 0) || s.lowLatencyVersion < lowLatency2Version || !s.extensions[extPresentID] {
		return false
	}
	id := vk.PhysicalDevicePresentIdFeaturesKHR{SType: vk.StructureTypePhysicalDevicePresentIdFeaturesKhr}
	vulkan12 := vk.PhysicalDeviceVulkan12Features{SType: vk.StructureTypePhysicalDeviceVulkan12Features, PNext: (*uintptr)(unsafe.Pointer(&id))}
	features := vk.PhysicalDeviceFeatures2{SType: vk.StructureTypePhysicalDeviceFeatures2, PNext: (*uintptr)(unsafe.Pointer(&vulkan12))}
	i.cmds.GetPhysicalDeviceFeatures2(device, &features)
	return id.PresentId != 0 && vulkan12.TimelineSemaphore != 0
}

// latencyTimeline is the semaphore of the device that the driver signals to
// begin a frame.
type latencyTimeline struct {
	mu    sync.Mutex // held while a frame waits
	fence *deviceFence
}

func (d *Device) initLowLatency() error {
	if !d.cmds.HasLowLatency2() {
		return errors.New("vulkan: the driver lacks a function of " + extLowLatency2)
	}
	fence, err := initTimelineFence(d.cmds, d.handle)
	if err != nil {
		return err
	}
	d.lowLatency = &latencyTimeline{fence: fence}
	return nil
}

func (d *Device) destroyLowLatency() {
	if d.lowLatency != nil {
		d.lowLatency.fence.destroy(d.cmds, d.handle)
		d.lowLatency = nil
	}
}

// surfaceLatency is the part of a Surface that outlives its swapchains.
type surfaceLatency struct {
	// mu guards the swapchain of the surface against the latency calls, which
	// may come from another goroutine than the one that draws.
	mu     sync.RWMutex
	mode   hal.LatencyMode
	config hal.SurfaceConfiguration

	frame    atomic.Uint64 // number of the frame that is being made
	acquired atomic.Uint64 // number of the last one that has a texture
	extra    atomic.Bool   // between LatencyExtraStart and LatencyExtraEnd
	stalled  atomic.Bool   // the driver did not wake us in time
}

var _ hal.LatencySurface = (*Surface)(nil)

// SetLatencyMode implements hal.LatencySurface.
func (s *Surface) SetLatencyMode(mode hal.LatencyMode) error {
	if mode.MinInterval < 0 || mode.MinInterval.Microseconds() > math.MaxUint32 {
		return fmt.Errorf("vulkan: latency mode: interval %v out of range", mode.MinInterval)
	}
	l := &s.latency
	l.mu.Lock()
	defer l.mu.Unlock()
	if mode.Active() && s.device != nil && s.device.lowLatency == nil {
		return hal.ErrLatencyUnsupported
	}
	old := l.mode
	l.mode = mode
	sc := s.swapchain
	if sc == nil || old == mode {
		return nil // the next swapchain takes it
	}
	var err error
	if sc.latency == mode.Active() {
		err = sc.setLatencyMode(mode)
	} else {
		// Only a swapchain made for it takes part.
		err = s.createSwapchain(s.device, &l.config)
	}
	if err != nil {
		l.mode = old
	}
	return err
}

// setLatencyMode hands the mode to the driver, for a swapchain that takes part.
func (sc *Swapchain) setLatencyMode(mode hal.LatencyMode) error {
	if !sc.latency {
		return nil
	}
	info := vk.LatencySleepModeInfoNV{
		SType:             vk.StructureTypeLatencySleepModeInfoNv,
		LowLatencyMode:    boolToVk(mode.LowLatency),
		LowLatencyBoost:   boolToVk(mode.Boost),
		MinimumIntervalUs: uint32(mode.MinInterval.Microseconds()),
	}
	sc.hostMu.Lock()
	result := sc.device.cmds.SetLatencySleepModeNV(sc.device.handle, sc.handle, &info)
	sc.hostMu.Unlock()
	runtime.KeepAlive(&info)
	if result != vk.Success {
		return mapVulkanResult("vkSetLatencySleepModeNV", result)
	}
	sc.surface.latency.stalled.Store(false)
	return nil
}

// BeginLatencyFrame implements hal.LatencySurface.
func (s *Surface) BeginLatencyFrame() (uint64, error) {
	l := &s.latency
	l.mu.RLock()
	defer l.mu.RUnlock()
	frame := l.frame.Load()
	sc := s.swapchain
	if sc == nil || !sc.latency {
		return 0, nil
	}
	if frame != 0 && frame != l.acquired.Load() {
		return frame, nil
	}
	frame = l.frame.Add(1)
	if l.stalled.Load() {
		return frame, nil
	}
	d := sc.device
	t := d.lowLatency
	t.mu.Lock()
	defer t.mu.Unlock()
	info := vk.LatencySleepInfoNV{
		SType:           vk.StructureTypeLatencySleepInfoNv,
		SignalSemaphore: t.fence.timelineSemaphore,
		Value:           t.fence.nextSignalValue(),
	}
	sc.hostMu.Lock()
	result := d.cmds.LatencySleepNV(d.handle, sc.handle, &info) // the wait is below
	sc.hostMu.Unlock()
	runtime.KeepAlive(&info)
	if result != vk.Success {
		return frame, mapVulkanResult("vkLatencySleepNV", result)
	}
	limit := latencySleepLimit + l.mode.MinInterval
	if err := t.fence.waitForValue(d.cmds, d.handle, info.Value, uint64(limit)); err != nil {
		l.stalled.Store(true)
		return frame, fmt.Errorf("vulkan: the driver did not begin the frame, so it no longer paces this surface: %w", err)
	}
	return frame, nil
}

// MarkLatency implements hal.LatencySurface.
func (s *Surface) MarkLatency(marker hal.LatencyMarker) {
	s.latency.mu.RLock()
	defer s.latency.mu.RUnlock()
	if marker == hal.LatencyExtraStart || marker == hal.LatencyExtraEnd {
		s.latency.extra.Store(marker == hal.LatencyExtraStart)
	}
	if sc := s.swapchain; sc != nil && sc.latency && marker.Valid() {
		sc.markLatency(s.latency.frame.Load(), vk.LatencyMarkerNV(marker))
	}
}

func (sc *Swapchain) markLatency(frame uint64, marker vk.LatencyMarkerNV) {
	if frame == 0 {
		return // BeginLatencyFrame numbers from 1
	}
	info := vk.SetLatencyMarkerInfoNV{SType: vk.StructureTypeSetLatencyMarkerInfoNv, PresentID: frame, Marker: marker}
	sc.hostMu.Lock()
	sc.device.cmds.SetLatencyMarkerNV(sc.device.handle, sc.handle, &info)
	sc.hostMu.Unlock()
	runtime.KeepAlive(&info)
}

// noteLatencyImage gives the image just acquired to the current frame. The
// next frame may begin before this one is presented.
func (sc *Swapchain) noteLatencyImage() {
	sc.imageFrame = 0
	if !sc.latency {
		return
	}
	if l := &sc.surface.latency; !l.extra.Load() {
		sc.imageFrame = l.frame.Load()
		l.acquired.Store(sc.imageFrame)
	}
}

// latencyPresentID returns the number to present the current image under, or
// zero. The numbers of a swapchain must grow
// (VUID-VkPresentIdKHR-presentIds-04999), so a frame that is presented twice
// has one the first time only.
func (sc *Swapchain) latencyPresentID() uint64 {
	frame := sc.imageFrame
	if frame <= sc.lastPresentID {
		return 0
	}
	sc.lastPresentID = frame
	return frame
}

// LatencyReport implements hal.LatencySurface.
func (s *Surface) LatencyReport(after uint64) (hal.LatencyReport, bool) {
	s.latency.mu.RLock()
	defer s.latency.mu.RUnlock()
	sc := s.swapchain
	if sc == nil || !sc.latency {
		return hal.LatencyReport{}, false
	}
	timings := make([]vk.LatencyTimingsFrameReportNV, latencyReports)
	for i := range timings {
		timings[i].SType = vk.StructureTypeLatencyTimingsFrameReportNv
	}
	info := vk.GetLatencyMarkerInfoNV{SType: vk.StructureTypeGetLatencyMarkerInfoNv, TimingCount: latencyReports, PTimings: &timings[0]}
	sc.hostMu.Lock()
	sc.device.cmds.GetLatencyTimingsNV(sc.device.handle, sc.handle, &info)
	sc.hostMu.Unlock()
	runtime.KeepAlive(&info)
	return latencyReportAfter(timings[:min(info.TimingCount, latencyReports)], after)
}

// latencyReportAfter picks the oldest finished report of a frame after the
// given one. The driver lists a frame as soon as it has its first marker.
func latencyReportAfter(timings []vk.LatencyTimingsFrameReportNV, after uint64) (hal.LatencyReport, bool) {
	var found *vk.LatencyTimingsFrameReportNV
	for i := range timings {
		t := &timings[i]
		if t.PresentID > after && t.GpuRenderEndTimeUs != 0 && (found == nil || t.PresentID < found.PresentID) {
			found = t
		}
	}
	if found == nil {
		return hal.LatencyReport{}, false
	}
	us := func(t uint64) time.Duration { return time.Duration(t) * time.Microsecond }
	return hal.LatencyReport{
		Frame:           found.PresentID,
		InputSample:     us(found.InputSampleTimeUs),
		SimulationStart: us(found.SimStartTimeUs),
		SimulationEnd:   us(found.SimEndTimeUs),
		RenderStart:     us(found.RenderSubmitStartTimeUs),
		RenderEnd:       us(found.RenderSubmitEndTimeUs),
		PresentStart:    us(found.PresentStartTimeUs),
		PresentEnd:      us(found.PresentEndTimeUs),
		DriverStart:     us(found.DriverStartTimeUs),
		DriverEnd:       us(found.DriverEndTimeUs),
		QueueStart:      us(found.OsRenderQueueStartTimeUs),
		QueueEnd:        us(found.OsRenderQueueEndTimeUs),
		GPUStart:        us(found.GpuRenderStartTimeUs),
		GPUEnd:          us(found.GpuRenderEndTimeUs),
	}, true
}
