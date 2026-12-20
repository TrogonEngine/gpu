//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"errors"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
)

func raySceneFixture() ([]RayGeometry, []RayInstance) {
	return []RayGeometry{
		{Vertices: [][3]float32{{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}}},
		{Vertices: [][3]float32{{-1, -1, 2}, {1, -1, 2}, {0, 1, 2}}},
	}, []RayInstance{
		{Transform: [12]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, CustomData: 17},
		{Geometry: 1, Transform: [12]float32{1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 1, 0}, CustomData: (1 << 24) - 1},
		{Transform: [12]float32{-1, 0, 0, -2, 0, 1, 0, 0, 0, 0, 1, 0}, CustomData: 0},
	}
}

func TestRaySceneValidation(t *testing.T) {
	limits := gputypes.DefaultLimits().UsingMinimumSupportedAccelerationStructureValues()
	geometry, instances := raySceneFixture()
	if size, err := validateRayScene(limits, geometry, instances); err != nil || size != 72 {
		t.Fatalf("valid geometry: size %d, %v", size, err)
	}
	for _, tc := range []struct {
		name   string
		modify func(l *gputypes.Limits, g []RayGeometry, ins []RayInstance)
	}{
		{"unbound vertex count", func(_ *gputypes.Limits, g []RayGeometry, _ []RayInstance) { g[0].VertexCount = 3 }},
		{"unbound vertex offset", func(_ *gputypes.Limits, g []RayGeometry, _ []RayInstance) { g[0].FirstVertex = 1 }},
		{"ambiguous geometry", func(_ *gputypes.Limits, g []RayGeometry, _ []RayInstance) {
			g[0].VertexBuffer = &Buffer{}
			g[0].VertexCount = 3
		}},
		{"incomplete buffered triangle", func(_ *gputypes.Limits, g []RayGeometry, _ []RayInstance) {
			g[0] = RayGeometry{VertexBuffer: &Buffer{}, VertexCount: 2}
		}},
		{"released input", func(_ *gputypes.Limits, g []RayGeometry, _ []RayInstance) {
			g[0] = RayGeometry{VertexBuffer: &Buffer{}, VertexCount: 3}
		}},
		{"incomplete triangle", func(_ *gputypes.Limits, g []RayGeometry, _ []RayInstance) { g[0].Vertices = g[0].Vertices[:2] }},
		{"invalid position", func(_ *gputypes.Limits, g []RayGeometry, _ []RayInstance) { g[0].Vertices[2][1] = float32(math.NaN()) }},
		{"unknown geometry", func(_ *gputypes.Limits, _ []RayGeometry, i []RayInstance) { i[1].Geometry = 2 }},
		{"custom data overflow", func(_ *gputypes.Limits, _ []RayGeometry, i []RayInstance) { i[0].CustomData = 1 << 24 }},
		{"singular transform", func(_ *gputypes.Limits, _ []RayGeometry, i []RayInstance) { i[1].Transform[0] = 0 }},
		{"nonfinite translation", func(_ *gputypes.Limits, _ []RayGeometry, i []RayInstance) { i[0].Transform[3] = float32(math.Inf(1)) }},
		{"primitive limit", func(l *gputypes.Limits, _ []RayGeometry, _ []RayInstance) { l.MaxBlasPrimitiveCount = 0 }},
		{"instance limit", func(l *gputypes.Limits, _ []RayGeometry, _ []RayInstance) { l.MaxTlasInstanceCount = 2 }},
		{"upload limit", func(l *gputypes.Limits, _ []RayGeometry, _ []RayInstance) { l.MaxBufferSize = 191 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := limits
			g, i := raySceneFixture()
			tc.modify(&l, g, i)
			if _, err := validateRayScene(l, g, i); err == nil {
				t.Fatal("invalid scene accepted")
			}
		})
	}
	for _, d := range []*Device{nil, {}} {
		if _, err := d.CreateRayScene(geometry, instances); !errors.Is(err, ErrReleased) {
			t.Fatalf("invalid device: %v", err)
		}
	}
}

func TestRaySceneLifetime(t *testing.T) {
	d := &Device{}
	released := 0
	s := &RayScene{owner: d, ref: core.NewResourceRef("scene", func() { released++ })}
	if _, _, err := s.binding(&Device{}); err == nil {
		t.Fatal("wrong device accepted")
	}
	_, ref, err := s.binding(d)
	if err != nil {
		t.Fatal(err)
	}
	s.Release()
	s.Release()
	if released != 0 || ref.RefCount() != 1 {
		t.Fatal("premature destruction")
	}
	if _, _, err = s.binding(d); !errors.Is(err, ErrReleased) {
		t.Fatalf("binding released scene: %v", err)
	}
	ref.Drop()
	if released != 1 {
		t.Fatal("final drop failed")
	}
}

func TestRaySceneVulkanBuild(t *testing.T) {
	if testing.Short() {
		t.Skip("requires Vulkan ray queries")
	}
	inst, err := CreateInstance(&InstanceDescriptor{Backends: gputypes.BackendsVulkan, Flags: gputypes.InstanceFlagsDebug})
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer inst.Release()
	for _, ad := range inst.EnumerateAdapters() {
		if !ad.Features().Contains(gputypes.FeatureRayQuery) {
			continue
		}
		t.Log("adapter", ad.Info().Name)
		d, err := ad.RequestDevice(&DeviceDescriptor{RequiredFeatures: gputypes.Features(gputypes.FeatureRayQuery), RequiredLimits: ad.Limits()})
		if err != nil {
			t.Fatal(err)
		}
		defer d.Release()
		g, in := raySceneFixture()
		for range 3 {
			scene, err := d.CreateRayScene(g, in)
			if err != nil {
				t.Fatal(err)
			}
			as, ref, err := scene.binding(d)
			scene.Release()
			if err != nil {
				t.Fatal(err)
			}
			if as == nil || as.NativeHandle() == 0 {
				t.Error("no top level handle")
			}
			ref.Drop()
		}
		return
	}
	t.Skip("no ray query device")
}
