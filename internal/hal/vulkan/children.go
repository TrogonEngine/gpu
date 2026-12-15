//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"sync"

	"github.com/trogonengine/gpu/internal/hal"
)

// deviceChildren records the objects a device created that are still alive,
// so that Device.Destroy can destroy them before vkDestroyDevice.
//
// WebGPU lets an application release a device while it still holds buffers,
// textures and pipelines; their own Release then does nothing. Vulkan
// requires every child object to be destroyed before its device
// (VUID-vkDestroyDevice-device-05137), so the device destroys what is left
// first (gogpu/wgpu#473). Descriptor sets and command buffers are not
// recorded: the pools they come from are destroyed with the device.
type deviceChildren struct {
	mu   sync.Mutex
	live map[any]struct{}
}

// add records obj, one of the pointer types destroyChild knows.
func (c *deviceChildren) add(obj any) {
	c.mu.Lock()
	if c.live == nil {
		c.live = make(map[any]struct{})
	}
	c.live[obj] = struct{}{}
	c.mu.Unlock()
}

// remove forgets obj and reports whether it was recorded. Of the callers
// that remove the same object, one gets true: the one that destroys it.
func (c *deviceChildren) remove(obj any) bool {
	c.mu.Lock()
	_, ok := c.live[obj]
	delete(c.live, obj)
	c.mu.Unlock()
	return ok
}

// list returns the recorded objects in the order they must be destroyed:
// pipelines before the layouts and modules they were built from, views
// before their textures, and memory-backed objects last. It does not forget
// them; destroying each removes it.
func (c *deviceChildren) list() []any {
	c.mu.Lock()
	defer c.mu.Unlock()
	var byRank [childRanks][]any
	n := 0
	for obj := range c.live {
		r := childRank(obj)
		byRank[r] = append(byRank[r], obj)
		n++
	}
	out := make([]any, 0, n)
	for _, objs := range byRank {
		out = append(out, objs...)
	}
	return out
}

const childRanks = 8

// childRank is the destruction rank of a recorded object (deviceChildren.list).
func childRank(obj any) int {
	switch obj.(type) {
	case *RenderPipeline, *ComputePipeline:
		return 0
	case *RenderBundle:
		return 1
	case *PipelineLayout:
		return 2
	case *BindGroupLayout, *ShaderModule:
		return 3
	case *TextureView, *Sampler:
		return 4
	case *QuerySet, *Fence:
		return 5
	case *Texture:
		return 6
	default:
		return 7 // *Buffer
	}
}

// track records obj as a live child of d.
func (d *Device) track(obj any) { d.children.add(obj) }

// untrack forgets obj and reports whether the caller is the one to destroy
// it: false when obj was destroyed already, by an earlier Destroy or by
// destroyChildren on another goroutine.
func (d *Device) untrack(obj any) bool { return d.children.remove(obj) }

// destroyChildren destroys every child the application did not destroy
// before the device. The GPU is idle. It destroys each through its Destroy
// method, so that a child the application destroys on another goroutine at
// the same time is destroyed once (untrack). It returns how many children
// there were.
func (d *Device) destroyChildren() int {
	objs := d.children.list()
	for _, obj := range objs {
		switch o := obj.(type) {
		case *RenderPipeline:
			d.DestroyRenderPipeline(o)
		case *ComputePipeline:
			d.DestroyComputePipeline(o)
		case *RenderBundle:
			d.DestroyRenderBundle(o)
		case *PipelineLayout:
			d.DestroyPipelineLayout(o)
		case *BindGroupLayout:
			d.DestroyBindGroupLayout(o)
		case *ShaderModule:
			d.DestroyShaderModule(o)
		case *TextureView:
			d.DestroyTextureView(o)
		case *Sampler:
			d.DestroySampler(o)
		case *QuerySet:
			d.DestroyQuerySet(o)
		case *Fence:
			d.DestroyFence(o)
		case *Texture:
			d.DestroyTexture(o)
		case *Buffer:
			d.DestroyBuffer(o)
		default:
			hal.Logger().Error("vulkan: unknown device child left at device destruction")
		}
	}
	return len(objs)
}
