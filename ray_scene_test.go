//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"
	_ "github.com/trogonengine/gpu/internal/hal/allbackends"
)

// forEachRayDevice runs f on a device of each native backend with ray queries.
func forEachRayDevice(t *testing.T, f func(*testing.T, *Device)) {
	t.Helper()
	for _, backend := range []struct {
		name string
		mask gputypes.Backends
	}{{"Vulkan", BackendsVulkan}, {"DX12", BackendsDX12}, {"Metal", BackendsMetal}} {
		t.Run(backend.name, func(t *testing.T) { f(t, rayTestDevice(t, backend.mask)) })
	}
}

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

func rayTestDevice(t *testing.T, backends gputypes.Backends) *Device {
	t.Helper()
	if testing.Short() {
		t.Skip("requires hardware ray queries")
	}
	inst, err := CreateInstance(&InstanceDescriptor{Backends: backends, Flags: gputypes.InstanceFlagsDebug})
	if err != nil {
		t.Skipf("backend unavailable: %v", err)
	}
	t.Cleanup(inst.Release)
	for _, ad := range inst.EnumerateAdapters() {
		if !ad.Features().Contains(gputypes.FeatureRayQuery) {
			continue
		}
		t.Log("adapter", ad.Info().Name)
		d, err := ad.RequestDevice(&DeviceDescriptor{RequiredFeatures: gputypes.Features(gputypes.FeatureRayQuery), RequiredLimits: ad.Limits()})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Release)
		return d
	}
	t.Skip("no ray query device")
	return nil
}

func TestRaySceneBuild(t *testing.T) { forEachRayDevice(t, testRaySceneBuild) }

func testRaySceneBuild(t *testing.T, d *Device) {
	g, in := raySceneFixture()
	for range 3 {
		scene, err := d.CreateRayScene(g, in)
		if err != nil {
			t.Fatal(err)
		}
		scene.Release()
		if _, err := d.CreateRaySceneCached(make([]RayGeometry, 2), in, scene, []uint32{1, 2}); !errors.Is(err, ErrReleased) {
			t.Fatalf("released scene: %v", err)
		}
	}
}

func TestRaySceneCached(t *testing.T) { forEachRayDevice(t, testRaySceneCached) }

func testRaySceneCached(t *testing.T, d *Device) {
	g, in := raySceneFixture()
	first, err := d.CreateRayScene(g, in)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Release()
	in[2].Transform[3] = -3
	empty := make([]RayGeometry, 2)
	moved, err := d.CreateRaySceneCached(empty, in, first, []uint32{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	defer moved.Release()

	first.Release()
	if _, err := d.CreateRaySceneCached(empty, in, first, []uint32{1, 2}); !errors.Is(err, ErrReleased) {
		t.Fatalf("released scene: %v", err)
	}
	g[0].Vertices = nil
	g[1].Vertices[0][2]++
	posed, err := d.CreateRaySceneCached(g, in, moved, []uint32{2, 1})
	if err != nil {
		t.Fatal(err)
	}
	defer posed.Release()

	moved.Release()
	// Record a final build using both the original and updated BLAS
	// after releasing both ancestor scenes.
	final, err := d.CreateRaySceneCached(empty, in[:2], posed, []uint32{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	posed.Release()
	defer final.Release()
	// A refit hint cannot override changed topology. Rebuild the second
	// geometry only and preserve the first geometry through the chain.
	g[1].Vertices = append(g[1].Vertices, [3]float32{3, 0, 0}, [3]float32{4, 0, 0}, [3]float32{3, 1, 0})
	expanded, err := d.CreateRaySceneCached(g, in[:2], final, []uint32{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	defer expanded.Release()

	final.Release()
}
