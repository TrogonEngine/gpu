//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"errors"
	"reflect"
	"testing"
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// fakeAcquireDriver answers the Vulkan calls of an acquire from memory. acquire
// and wait hold the results of the next vkAcquireNextImageKHR and
// vkWaitForFences.
type fakeAcquireDriver struct {
	acquire, wait vk.Result
	acquireSems   []uintptr // the semaphore of each vkAcquireNextImageKHR
	acquireFences []uintptr // and its fence
	waits, resets int
}

// set replaces one unexported command of cmds by a Go function.
func (*fakeAcquireDriver) set(t *testing.T, cmds *vk.Commands, name string, fn any) {
	t.Helper()
	field := reflect.ValueOf(cmds).Elem().FieldByName(name)
	if !field.IsValid() {
		t.Fatalf("vk.Commands has no field %s", name)
	}
	*(*uintptr)(unsafe.Pointer(field.UnsafeAddr())) = ffi.NewCallback(fn)
}

// newFakeAcquireSurface returns a configured two-image surface whose acquires
// are answered by the returned driver.
func newFakeAcquireSurface(t *testing.T) (*Surface, *fakeAcquireDriver) {
	t.Helper()
	if err := vk.InitSignatures(); err != nil {
		t.Fatalf("InitSignatures: %v", err)
	}
	driver := &fakeAcquireDriver{}
	cmds := &vk.Commands{}
	driver.set(t, cmds, "acquireNextImageKHR", func(_, _, _, semaphore, fence, _ uintptr) uintptr {
		driver.acquireSems = append(driver.acquireSems, semaphore)
		driver.acquireFences = append(driver.acquireFences, fence)
		return uintptr(uint32(driver.acquire)) // the image index stays 0
	})
	driver.set(t, cmds, "waitForFences", func(_, _, _, _, _ uintptr) uintptr {
		driver.waits++
		return uintptr(uint32(driver.wait))
	})
	driver.set(t, cmds, "resetFences", func(_, _, _ uintptr) uintptr {
		driver.resets++
		return 0
	})

	device := &Device{cmds: cmds, handle: 1}
	device.queue = &Queue{device: device}
	swapchain := &Swapchain{
		handle:             1,
		device:             device,
		images:             []vk.Image{1, 2},
		surfaceTextures:    []*SwapchainTexture{{}, {}},
		presentPools:       make([]presentSemaphorePool, 2),
		imageLayouts:       make([]vk.ImageLayout, 2),
		acquireSemaphores:  []vk.Semaphore{11, 12, 13},
		acquireFenceValues: make([]uint64, 3),
		acquireFence:       21,
	}
	return &Surface{handle: 1, swapchain: swapchain, device: device}, driver
}

// An acquire that times out is the caller's cue to skip the frame: it must be
// hal.ErrTimeout, the error wgpu exports, and the swapchain must stay healthy.
// The driver signals neither the semaphore nor the fence of an acquire that got
// no image, so the next acquire passes the same pair again, and nothing waits
// on the fence or makes Submit wait on the semaphore in between.
func TestAcquireTimeoutIsErrTimeoutAndKeepsTheSwapchain(t *testing.T) {
	surface, driver := newFakeAcquireSurface(t)
	swapchain := surface.swapchain

	driver.acquire = vk.Timeout
	for range 2 {
		texture, err := surface.AcquireTexture(nil)
		if texture != nil || !errors.Is(err, hal.ErrTimeout) {
			t.Fatalf("AcquireTexture = %v, %v, want no texture and hal.ErrTimeout", texture, err)
		}
	}
	if swapchain.broken || swapchain.imageAcquired {
		t.Errorf("after a timeout: broken %v, imageAcquired %v, want neither", swapchain.broken, swapchain.imageAcquired)
	}
	if swapchain.currentAcquireSem != 0 || len(surface.device.queue.activeSwapchains) != 0 {
		t.Error("a timed-out acquire left a semaphore for the next submit to wait on")
	}
	if driver.waits != 0 || driver.resets != 0 {
		t.Errorf("after a timeout: %d fence waits and %d resets, want none on a fence nothing signals", driver.waits, driver.resets)
	}

	driver.acquire = vk.Success
	if _, err := surface.AcquireTexture(nil); err != nil {
		t.Fatalf("AcquireTexture after two timeouts: %v", err)
	}
	if want := []uintptr{11, 11, 11}; !reflect.DeepEqual(driver.acquireSems, want) {
		t.Errorf("acquire semaphores = %v, want %v", driver.acquireSems, want)
	}
	if want := []uintptr{21, 21, 21}; !reflect.DeepEqual(driver.acquireFences, want) {
		t.Errorf("acquire fences = %v, want %v", driver.acquireFences, want)
	}
	if driver.waits != 1 || driver.resets != 1 {
		t.Errorf("after the image: %d fence waits and %d resets, want 1 of each", driver.waits, driver.resets)
	}
	if swapchain.nextAcquireIdx != 1 {
		t.Errorf("next acquire semaphore index = %d, want 1", swapchain.nextAcquireIdx)
	}
}

// hal.ErrTimeout tells the caller not to reconfigure. An image whose fence is
// never signaled breaks the swapchain, which only a reconfigure repairs, so
// neither that acquire nor a later one may answer it.
func TestAcquireOfABrokenSwapchainIsNotErrTimeout(t *testing.T) {
	surface, driver := newFakeAcquireSurface(t)
	driver.wait = vk.Timeout
	for i := range 2 {
		if _, err := surface.AcquireTexture(nil); err == nil || errors.Is(err, hal.ErrTimeout) {
			t.Errorf("acquire %d = %v, want an error other than hal.ErrTimeout", i, err)
		}
	}
	if !surface.swapchain.broken {
		t.Error("a fence that was not signaled left the swapchain unbroken")
	}
}

func TestAcquireFailuresKeepTheirIdentity(t *testing.T) {
	for _, test := range []struct {
		name   string
		result vk.Result
		want   error
	}{
		{"out of date", vk.ErrorOutOfDateKhr, hal.ErrSurfaceOutdated},
		{"surface lost", vk.ErrorSurfaceLostKhr, hal.ErrSurfaceLost},
		{"device lost", vk.ErrorDeviceLost, hal.ErrDeviceLost},
	} {
		t.Run(test.name, func(t *testing.T) {
			surface, driver := newFakeAcquireSurface(t)
			driver.acquire = test.result
			_, err := surface.AcquireTexture(nil)
			if !errors.Is(err, test.want) || errors.Is(err, hal.ErrTimeout) {
				t.Errorf("AcquireTexture = %v, want %v and not hal.ErrTimeout", err, test.want)
			}
			if !surface.swapchain.broken {
				t.Error("the swapchain was left unbroken")
			}
		})
	}
}
