//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"sync"
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// TestRenderPassCacheConcurrentUse asks a new device for the same render pass
// from many goroutines, as building pipelines in parallel does. All must share
// one cache: a second one would lose its render passes. Run it with -race.
func TestRenderPassCacheConcurrentUse(t *testing.T) {
	device, destroyInstance := openFirstDevice(t)
	defer destroyInstance()
	defer device.Destroy()
	d := device.(*Device)

	key := RenderPassKey{
		ColorCount:  1,
		SampleCount: vk.SampleCountFlagBits(1),
		Colors: [hal.MaxColorAttachments]ColorAttachmentKeyEntry{{
			Format:      vk.FormatR8g8b8a8Unorm,
			LoadOp:      vk.AttachmentLoadOpClear,
			StoreOp:     vk.AttachmentStoreOpStore,
			FinalLayout: vk.ImageLayoutColorAttachmentOptimal,
		}},
	}
	var (
		caches [16]*RenderPassCache
		passes [16]vk.RenderPass
		errs   [16]error
		wg     sync.WaitGroup
	)
	start := make(chan struct{})
	for i := range caches {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			caches[i] = d.GetRenderPassCache()
			passes[i], errs[i] = caches[i].GetOrCreateRenderPass(key)
		}()
	}
	close(start)
	wg.Wait()
	for i := range caches {
		if errs[i] != nil {
			t.Fatalf("GetOrCreateRenderPass: %v", errs[i])
		}
		if caches[i] != caches[0] || passes[i] != passes[0] {
			t.Errorf("goroutine %d got another cache or render pass", i)
		}
	}
	if tile := caches[0].rateTile; tile != d.shadingRateTile {
		t.Errorf("the cache's shading rate tile is %v, not %v", tile, d.shadingRateTile)
	}
}
