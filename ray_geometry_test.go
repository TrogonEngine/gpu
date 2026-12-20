//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

func TestRaySceneCachedValidation(t *testing.T) {
	limits := gputypes.DefaultLimits().UsingMinimumSupportedAccelerationStructureValues()
	g, instances := raySceneFixture()
	g[0].Vertices = nil
	reuse := []uint32{2, 0}
	check := func(old int, indices []uint32, want int) {
		t.Helper()
		n, err := validateRaySceneCached(limits, g, instances, old, indices)
		if want < 0 && err == nil || want >= 0 && (err != nil || n != want) {
			t.Fatalf("previous count %d, reuse %v: upload %d, error %v, want %d", old, indices, n, err, want)
		}
	}
	check(2, reuse, 36)          // only geometry 1 needs a vertex upload
	check(2, []uint32{2, 1}, 36) // replacement vertices also need an upload
	check(1, reuse, -1)
	check(0, reuse, -1)
	check(2, []uint32{1}, -1)
	check(2, []uint32{1, 0, 0}, -1)
	check(2, []uint32{2, 3}, -1)
	check(2, nil, -1)
	check(2, []uint32{0, 0}, -1)
	g[1].Vertices[0][0] = float32(math.NaN())
	check(2, []uint32{2, 1}, -1)
	g[1].Vertices = nil
	check(2, []uint32{2, 1}, 0)
	check(2, []uint32{1, 1}, 0)
	instances[0].Geometry = 2
	check(2, []uint32{2, 1}, -1)
}

// Keep the first TLAS alive through building its replacement. The next
// scene references one original BLAS twice. When we drop the snapshot,
// the old TLAS and unused BLAS must die without touching the shared one.
func TestRaySceneCachedLifetime(t *testing.T) {
	d := &Device{}
	dev := &rayLifetimeDevice{}
	shared, unused := new(testRayAS), new(testRayAS)
	tlas0, tlas1 := new(testRayAS), new(testRayAS)
	first := raySceneBuild{
		dev: dev, instanceCount: 2, blas: []rayBLAS{{as: shared}, {as: unused}},
		structures: []hal.AccelerationStructure{shared, unused, tlas0},
	}
	old := first.finish(d)
	first.cleanup()
	previous, err := old.snapshot(d)
	if err != nil {
		t.Fatal(err)
	}
	old.Release()
	if _, err := old.snapshot(d); !errors.Is(err, ErrReleased) || len(dev.dead) != 0 {
		t.Fatalf("release while building invalidated snapshot: %v, %v", err, dev.dead)
	}
	second := raySceneBuild{
		dev: dev, previous: previous, instanceCount: 2,
		blas:       []rayBLAS{previous.blas[0], previous.blas[0]},
		structures: []hal.AccelerationStructure{tlas1},
	}
	scene := second.finish(d)
	second.cleanup()
	if !slices.Equal(dev.dead, []hal.AccelerationStructure{tlas0, unused}) {
		t.Fatalf("previous scene still retained or shared geometry freed: %v", dev.dead)
	}
	_, ref, err := scene.binding(d)
	if err != nil {
		t.Fatal(err)
	}
	scene.Release()
	if len(dev.dead) != 2 {
		t.Fatal("binding did not keep reused geometry alive")
	}
	ref.Drop()
	if !slices.Equal(dev.dead, []hal.AccelerationStructure{tlas0, unused, tlas1, shared}) {
		t.Fatalf("expected each handle released exactly once in dependency order: %v", dev.dead)
	}
}

type rayLifetimeDevice struct {
	hal.Device
	dead []hal.AccelerationStructure
}

func (d *rayLifetimeDevice) DestroyAccelerationStructure(as hal.AccelerationStructure) {
	d.dead = append(d.dead, as)
}

func TestRaySceneCachedVulkan(t *testing.T) {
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
		if moved.tlas == first.tlas || moved.blas[0].ref != first.blas[0].ref || moved.blas[1].ref != first.blas[1].ref {
			t.Fatal("changing transforms should replace only the TLAS")
		}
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
		if posed.blas[0].ref != moved.blas[1].ref || posed.blas[1].ref == moved.blas[0].ref || posed.blas[1].ref == moved.blas[1].ref {
			t.Fatal("reordered scene failed to isolate a replacement geometry")
		}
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
		if expanded.blas[0].ref != final.blas[0].ref || expanded.blas[1].ref == final.blas[1].ref || expanded.blas[1].vertexCount != 6 {
			t.Fatal("changed vertex count must rebuild exactly the changed geometry")
		}
		final.Release()
		return
	}
	t.Skip("no ray query device")
}

// Record the data the HAL would consume without depending on a Vulkan
// adapter. The fake queue rejects the submission after encoding so cleanup
// also exercises mixed ownership of reused and newly allocated BLASes.
type rayPlanDevice struct {
	rayBuildDevice
	scratch, addresses []uint64
}

func (d *rayPlanDevice) CreateBuffer(desc *hal.BufferDescriptor) (hal.Buffer, error) {
	if desc.Usage&gputypes.BufferUsageAccelerationStructureScratch != 0 {
		d.scratch = append(d.scratch, desc.Size)
	}
	d.buffers++
	return nil, nil
}

func (d *rayPlanDevice) GetAccelerationStructureDeviceAddress(hal.AccelerationStructure) uint64 {
	return uint64(len(d.structures))
}

func (d *rayPlanDevice) TlasInstanceToBytes(in hal.TlasInstance) []byte {
	d.addresses = append(d.addresses, in.BlasAddress)
	return make([]byte, rayInstanceStride)
}

type rayPlanQueue struct {
	rayBuildQueue
	uploads []int
}

func (q *rayPlanQueue) WriteFreshBuffer(_ hal.Buffer, _ uint64, data []byte) error {
	q.uploads = append(q.uploads, len(data))
	return nil
}

func TestRaySceneCachedBuildPlan(t *testing.T) {
	g, instances := raySceneFixture()
	prev := raySceneSnapshot{
		tlas: new(testRayAS), instanceCount: 3,
		blas: []rayBLAS{
			{as: new(testRayAS), address: 10, vertexCount: 3},
			{as: new(testRayAS), address: 20, vertexCount: 3},
		},
	}
	expanded := RayGeometry{Vertices: append(slices.Clone(g[1].Vertices), g[0].Vertices...)}
	type as = hal.AccelerationStructure
	for _, tc := range []struct {
		name      string
		geometry  []RayGeometry
		n         int
		reuse     []uint32
		uploads   []int
		addresses []uint64
		sources   []as
	}{
		{"fresh", g, 3, nil, []int{72, 192}, []uint64{1, 2, 1}, []as{nil, nil, nil}},
		{"transform", make([]RayGeometry, 2), 3, []uint32{1, 2}, []int{192}, []uint64{10, 20, 10}, []as{prev.tlas}},
		{"reordered pose", []RayGeometry{{}, g[1]}, 3, []uint32{2, 1}, []int{36, 192}, []uint64{20, 1, 20}, []as{prev.blas[0].as, prev.tlas}},
		{"new triangle", []RayGeometry{expanded, {}}, 3, []uint32{1, 2}, []int{72, 192}, []uint64{1, 20, 1}, []as{nil, prev.tlas}},
		{"fewer instances", make([]RayGeometry, 2), 2, []uint32{2, 1}, []int{128}, []uint64{20, 10}, []as{nil}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dev := &rayPlanDevice{}
			q := &rayPlanQueue{rayBuildQueue: rayBuildQueue{fail: true}}
			b := raySceneBuild{dev: dev, queue: q, limit: 1024}
			if tc.reuse != nil {
				b.previous = prev
			}
			limits := gputypes.DefaultLimits().UsingMinimumSupportedAccelerationStructureValues()
			size, err := validateRaySceneCached(limits, tc.geometry, instances[:tc.n], len(b.previous.blas), tc.reuse)
			if err != nil {
				t.Fatal(err)
			}
			err = b.create(tc.geometry, instances[:tc.n], size, tc.reuse)
			b.cleanup()
			if err == nil || dev.freed != 1 || len(dev.structures) != 0 || dev.buffers != 0 {
				t.Fatalf("expected failed submission and complete cleanup, got %v", err)
			}
			if !slices.Equal(q.uploads, tc.uploads) || !slices.Equal(dev.addresses, tc.addresses) {
				t.Fatalf("uploads %v, addresses %v, want %v and %v", q.uploads, dev.addresses, tc.uploads, tc.addresses)
			}
			if len(b.builds) != len(tc.sources) || len(dev.scratch) != len(tc.sources) {
				t.Fatalf("got %d builds and %d scratch allocations for %d structures", len(b.builds), len(dev.scratch), len(tc.sources))
			}
			for i, src := range tc.sources {
				desc := b.builds[i]
				mode, scratch := hal.AccelerationStructureBuildModeBuild, uint64(512)
				if src != nil {
					mode, scratch = hal.AccelerationStructureBuildModeUpdate, 128
				}
				if desc.Mode != mode || desc.SourceAccelerationStructure != src || desc.DestinationAccelerationStructure == src ||
					desc.Flags&gputypes.ASFlagAllowUpdate == 0 || dev.scratch[i] != scratch {
					t.Fatalf("build %d got mode %d, scratch %d and source %p, want %d, %d and %p", i, desc.Mode, dev.scratch[i], desc.SourceAccelerationStructure, mode, scratch, src)
				}
			}
		})
	}
}
