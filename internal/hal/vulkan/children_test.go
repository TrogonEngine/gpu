//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import "testing"

// take hands the live children back in destruction order, pipelines first
// and memory-backed objects last, and forgets them.
func TestDeviceChildrenTakeOrder(t *testing.T) {
	var c deviceChildren
	buffer, texture, view := &Buffer{}, &Texture{}, &TextureView{}
	sampler, bgl, layout := &Sampler{}, &BindGroupLayout{}, &PipelineLayout{}
	module, render, compute := &ShaderModule{}, &RenderPipeline{}, &ComputePipeline{}
	querySet, fence, bundle := &QuerySet{}, &Fence{}, &RenderBundle{}
	for _, obj := range []any{buffer, texture, view, sampler, bgl, layout, module, render, compute, querySet, fence, bundle} {
		c.add(obj)
	}
	removed := &Buffer{}
	c.add(removed)
	c.remove(removed)

	got := c.take()
	if len(got) != 12 {
		t.Fatalf("take returned %d objects, want 12", len(got))
	}
	pos := make(map[any]int, len(got))
	for i, obj := range got {
		pos[obj] = i
	}
	if _, ok := pos[removed]; ok {
		t.Error("take returned a removed object")
	}
	before := [][2]any{
		{render, layout}, {compute, layout}, {render, module}, {bundle, layout},
		{layout, bgl}, {view, texture}, {sampler, texture}, {querySet, texture},
		{fence, texture}, {texture, buffer},
	}
	for _, pair := range before {
		if pos[pair[0]] >= pos[pair[1]] {
			t.Errorf("%T destroyed at %d, after %T at %d", pair[0], pos[pair[0]], pair[1], pos[pair[1]])
		}
	}
	if again := c.take(); len(again) != 0 {
		t.Errorf("second take returned %d objects, want none", len(again))
	}
}
