// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm)

package vulkan

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// TestPipelineCacheWrittenOnlyWhenChanged opens a device several times over one
// cache file. A device that compiles nothing new must leave the file alone: the
// blob is written whole, and programs that open many devices wrote terabytes.
func TestPipelineCacheWrittenOnlyWhenChanged(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"XDG_CACHE_HOME", "LocalAppData", "HOME"} {
		t.Setenv(name, dir)
	}
	if err := vk.Init(); err != nil {
		t.Skipf("Vulkan not available: %v", err)
	}
	instance, err := Backend{}.CreateInstance(&hal.InstanceDescriptor{Backends: gputypes.BackendsVulkan})
	if err != nil {
		t.Skipf("Vulkan instance creation failed: %v", err)
	}
	defer instance.Destroy()
	adapters := instance.EnumerateAdapters(nil)
	if len(adapters) == 0 {
		t.Skip("no Vulkan adapters found")
	}

	// run compiles one compute pipeline per value on a new device, destroys the
	// device and reports whether that wrote the cache file. It backdates the file
	// afterwards: a new file can reuse the inode of the one it replaces.
	old := time.Unix(1_000_000_000, 0)
	run := func(values ...int) bool {
		t.Helper()
		open, err := adapters[0].Adapter.Open(0, adapters[0].Capabilities.Limits)
		if err != nil {
			t.Fatalf("Open: %v", err)
		}
		dev := open.Device.(*Device)
		path := dev.pipelineCachePath
		for _, value := range values {
			compileComputePipeline(t, dev, value)
		}
		_ = dev.WaitIdle()
		dev.Destroy()
		info, err := os.Stat(path)
		if err != nil {
			t.Fatalf("pipeline cache not saved: %v", err)
		}
		if err := os.Chtimes(path, old, old); err != nil {
			t.Fatal(err)
		}
		return !info.ModTime().Equal(old)
	}

	if !run(1) {
		t.Error("the first pipeline was not saved")
	}
	if run(1) {
		t.Error("the cache was rewritten though its pipeline was already in it")
	}
	if run() {
		t.Error("the cache was rewritten by a device that compiled nothing")
	}
	if !run(2) {
		t.Error("a new pipeline was not saved")
	}
}

func compileComputePipeline(t *testing.T, dev *Device, value int) {
	t.Helper()
	module, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{
		Source: hal.ShaderSource{WGSL: fmt.Sprintf(`
var<workgroup> cell: atomic<u32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    atomicAdd(&cell, id.x * %du);
}
`, value)},
	})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	defer dev.DestroyShaderModule(module)
	layout, err := dev.CreatePipelineLayout(&hal.PipelineLayoutDescriptor{})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	defer dev.DestroyPipelineLayout(layout)
	pipeline, err := dev.CreateComputePipeline(&hal.ComputePipelineDescriptor{
		Layout:  layout,
		Compute: hal.ComputeState{Module: module, EntryPoint: "main"},
	})
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	dev.DestroyComputePipeline(pipeline)
}
