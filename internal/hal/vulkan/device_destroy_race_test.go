//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"sync"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// openFirstDevice opens a device on the first Vulkan adapter, or skips.
func openFirstDevice(t *testing.T) (hal.Device, func()) {
	t.Helper()
	if err := vk.Init(); err != nil {
		t.Skipf("Vulkan not available: %v", err)
	}
	instance, err := Backend{}.CreateInstance(&hal.InstanceDescriptor{Backends: gputypes.BackendsVulkan})
	if err != nil {
		t.Skipf("Vulkan instance creation failed: %v", err)
	}
	adapters := instance.EnumerateAdapters(nil)
	if len(adapters) == 0 {
		instance.Destroy()
		t.Skip("no Vulkan adapter")
	}
	open, err := adapters[0].Adapter.Open(0, adapters[0].Capabilities.Limits)
	if err != nil {
		instance.Destroy()
		t.Fatalf("Open: %v", err)
	}
	return open.Device, instance.Destroy
}

// A child destroyed on one goroutine while the device is destroyed on
// another is destroyed once: before the device, by its own Destroy, or with
// the device, after which its Destroy does nothing. Core can do this: it
// runs deferred destroys from Queue.Submit and Device.Poll outside the lock
// Device.Destroy takes, and the GC runs Release cleanups on a goroutine of
// its own. Run with -race, which reports the unsynchronized reads of the
// device and child handles otherwise.
func TestDeviceDestroyRacesChildDestroy(t *testing.T) {
	for range 10 {
		device, destroyInstance := openFirstDevice(t)
		children := make([]func(), 0, 4*32)
		for range 32 {
			buf, err := device.CreateBuffer(&hal.BufferDescriptor{Size: 256, Usage: gputypes.BufferUsageStorage})
			if err != nil {
				t.Fatalf("CreateBuffer: %v", err)
			}
			tex, err := device.CreateTexture(&hal.TextureDescriptor{
				Size: hal.Extent3D{Width: 4, Height: 4, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
				Dimension: gputypes.TextureDimension2D, Format: gputypes.TextureFormatRGBA8Unorm,
				Usage: gputypes.TextureUsageTextureBinding,
			})
			if err != nil {
				t.Fatalf("CreateTexture: %v", err)
			}
			view, err := device.CreateTextureView(tex, &hal.TextureViewDescriptor{})
			if err != nil {
				t.Fatalf("CreateTextureView: %v", err)
			}
			sampler, err := device.CreateSampler(&hal.SamplerDescriptor{})
			if err != nil {
				t.Fatalf("CreateSampler: %v", err)
			}
			children = append(children,
				func() { device.DestroySampler(sampler) },
				func() { device.DestroyTextureView(view) },
				func() { device.DestroyTexture(tex) },
				func() { device.DestroyBuffer(buf) })
		}
		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for _, destroy := range children {
				destroy()
			}
		}()
		close(start)
		device.Destroy()
		wg.Wait()
		destroyInstance()
	}
}
