// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"encoding/binary"
	"testing"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/dx12/d3d12"
)

// Inline ray queries need both tier 1.1 and shader model 6.5. A device with
// only one of them must not offer the feature or its limits.
func TestRayQuerySupport(t *testing.T) {
	for _, tt := range []struct {
		tier  uint32
		model d3d12.D3D_SHADER_MODEL
		want  bool
	}{
		{0, d3d12.D3D_SHADER_MODEL_6_5, false},
		{10, d3d12.D3D_SHADER_MODEL_6_5, false},
		{11, d3d12.D3D_SHADER_MODEL_6_4, false},
		{11, d3d12.D3D_SHADER_MODEL_6_5, true},
	} {
		adapter := &Adapter{capabilities: AdapterCapabilities{RaytracingTier: tt.tier, ShaderModel: tt.model}}
		if got := adapter.Features().Contains(gputypes.FeatureRayQuery); got != tt.want {
			t.Errorf("tier %d, shader model %#x: ray queries %v, want %v", tt.tier, tt.model, got, tt.want)
		}
		var caps hal.Capabilities
		adapter.capabilities.applyRayQueryLimits(&caps)
		if got := caps.Limits.MaxTlasInstanceCount != 0; got != tt.want {
			t.Errorf("tier %d, shader model %#x: limits %v, want %v", tt.tier, tt.model, got, tt.want)
		}
		if tt.want && caps.AlignmentsMask.RayTracingScratchBufferAlignment != 256 {
			t.Errorf("scratch alignment %d, want 256", caps.AlignmentsMask.RayTracingScratchBufferAlignment)
		}
	}
	if size := unsafe.Sizeof(d3d12.D3D12_FEATURE_DATA_D3D12_OPTIONS5{}); size != 12 {
		t.Errorf("OPTIONS5 is %d bytes, want 12: the runtime refuses another size", size)
	}
}

// A pipeline that binds a scene must leave FXC, which has no ray queries.
func TestHasScene(t *testing.T) {
	buffer := &BindGroupLayout{entries: []BindGroupLayoutEntry{{Type: BindingTypeStorageBuffer}}}
	scene := &BindGroupLayout{entries: []BindGroupLayoutEntry{{Type: BindingTypeStorageBuffer}, {Type: BindingTypeAccelerationStructure}}}
	if hasScene(nil) || hasScene([]*BindGroupLayout{buffer}) {
		t.Error("found a scene in a layout without one")
	}
	if !hasScene([]*BindGroupLayout{buffer, scene}) {
		t.Error("missed the scene of the second group")
	}
}

func TestSceneDescriptor(t *testing.T) {
	var desc d3d12.D3D12_SHADER_RESOURCE_VIEW_DESC
	desc.SetRaytracingAccelerationStructure(0x1234567890)
	if desc.ViewDimension != 11 {
		t.Errorf("view dimension %d, want 11", desc.ViewDimension)
	}
	if got := binary.LittleEndian.Uint64(desc.Union[:8]); got != 0x1234567890 {
		t.Errorf("location %#x", got)
	}
	if _, err := sceneAddress(3, gputypes.BindGroupEntry{Resource: gputypes.BufferBinding{Buffer: 1}}); err == nil {
		t.Error("took a buffer for a scene")
	}
}

// The states a build asks of its buffers.
func TestRayBufferStates(t *testing.T) {
	for _, tt := range []struct {
		usage gputypes.BufferUsage
		want  d3d12.D3D12_RESOURCE_STATES
	}{
		{gputypes.BufferUsageBlasInput, d3d12.D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE},
		{gputypes.BufferUsageTlasInput, d3d12.D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE},
		{gputypes.BufferUsageAccelerationStructureScratch, d3d12.D3D12_RESOURCE_STATE_UNORDERED_ACCESS},
		{gputypes.BufferUsageStorage | gputypes.BufferUsageCopyDst, d3d12.D3D12_RESOURCE_STATE_UNORDERED_ACCESS},
	} {
		if got := bufferUsageToD3D12State(tt.usage); got != tt.want {
			t.Errorf("usage %#x: state %#x, want %#x", tt.usage, got, tt.want)
		}
	}
}
