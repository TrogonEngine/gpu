//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import "testing"

// list hands the live children back in destruction order, pipelines first
// and memory-backed objects last; remove tells the one caller that removes
// an object that it is its to destroy.
func TestDeviceChildrenListOrder(t *testing.T) {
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
	if !c.remove(removed) {
		t.Error("remove of a recorded object reported false")
	}
	if c.remove(removed) {
		t.Error("second remove of an object reported true")
	}

	got := c.list()
	if len(got) != 12 {
		t.Fatalf("list returned %d objects, want 12", len(got))
	}
	pos := make(map[any]int, len(got))
	for i, obj := range got {
		pos[obj] = i
	}
	if _, ok := pos[removed]; ok {
		t.Error("list returned a removed object")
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
	for _, obj := range got {
		if !c.remove(obj) {
			t.Errorf("remove of listed %T reported false", obj)
		}
	}
	if again := c.list(); len(again) != 0 {
		t.Errorf("list after removing every object returned %d, want none", len(again))
	}
}
