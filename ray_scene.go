//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"errors"
	"github.com/trogonengine/gpu/internal/device"
	"github.com/trogonengine/gpu/internal/resource"
)

// RayGeometry holds opaque triangles in object space. Each consecutive
// triple of vertices is one primitive, in shader primitive_index order.
type RayGeometry struct {
	Vertices [][3]float32
	// VertexBuffer optionally supplies GPU-produced float3 positions at a
	// 16-byte stride instead of Vertices. The storage and BLAS input buffer
	// must have been written on this queue before building, by a submission
	// or by Queue.WriteBuffer. Supply finite
	// positions, and serialize updates and Release with scene creation.
	VertexBuffer             *Buffer
	FirstVertex, VertexCount uint32
}

// RayInstance places one geometry in a ray query scene.
type RayInstance struct {
	Geometry   uint32      // zero-based index into the geometry slice
	Transform  [12]float32 // invertible row-major 3x4 object-to-world transform
	CustomData uint32      // shader instance_custom_data, at most 24 bits
}

// RayScene owns one top-level acceleration structure and an immutable
// bottom-level structure for each geometry. Multiple instances can refer
// to the same geometry. Release the scene before releasing the device.
type RayScene struct{ impl *device.RayScene }

func raySceneImpl(s *RayScene) *device.RayScene {
	if s == nil {
		return nil
	}
	return s.impl
}

// Release drops the application's reference. Live bind groups continue to
// hold the acceleration structures until the GPU is finished using them.
func (s *RayScene) Release() { raySceneImpl(s).Release() }

func (g RayGeometry) unwrap() (device.RayGeometry, error) {
	if g.VertexBuffer != nil && g.VertexBuffer.impl == nil {
		return device.RayGeometry{}, ErrReleased
	}
	return device.RayGeometry{Vertices: g.Vertices, VertexBuffer: bufferImpl(g.VertexBuffer), FirstVertex: g.FirstVertex, VertexCount: g.VertexCount}, nil
}

func (i RayInstance) unwrap() device.RayInstance { return device.RayInstance(i) }

// CreateRayScene builds a ray query scene. Request FeatureRayQuery
// and the adapter's acceleration structure limits when creating the device.
// This operation enqueues the build on the device queue. Subsequent
// submissions on that queue can use the returned scene immediately. Run it
// serially with queue submissions. Input slices can be reused on return.
func (d *Device) CreateRayScene(geometry []RayGeometry, instances []RayInstance) (*RayScene, error) {
	return d.CreateRaySceneCached(geometry, instances, nil, nil)
}

// CreateRaySceneCached builds an immutable scene, optionally sharing
// bottom-level structures with a previous scene on this device. The
// optional reuse slice has one entry per geometry. A zero entry requests a
// fresh build. A nonzero entry is one plus the previous geometry index.
// Leave both vertex sources empty to reuse it, or pass replacement vertices
// to request an update. A nil reuse slice requests all fresh BLAS builds.
// Same-size triangle lists and instance arrays support out-of-place
// refits. Changes in primitive count trigger a fresh build at that level.
//
// Only triangles that need building are uploaded. The previous scene
// remains valid and can be released independently after the call.
func (d *Device) CreateRaySceneCached(geometry []RayGeometry, instances []RayInstance, previous *RayScene, reuse []uint32) (*RayScene, error) {
	if d == nil || d.impl == nil {
		return nil, ErrReleased
	}
	return d.buildRayScene(geometry, instances, previous, reuse, nil)
}

// CreateRayScenePatched refits a scene without uploading unchanged instances.
// Geometry slots and instance-to-geometry assignments must be unchanged.
// Supply an empty RayGeometry for each unchanged geometry. Supply all users
// of every replaced geometry because its device address will change.
// Slots are strictly increasing zero-based indices into the previous scene,
// one per replacement instance. The previous scene remains immutable.
func (d *Device) CreateRayScenePatched(geometry []RayGeometry, instances []RayInstance, previous *RayScene, slots []uint32) (*RayScene, error) {
	if d == nil || d.impl == nil {
		return nil, ErrReleased
	}
	if slots == nil {
		slots = []uint32{}
	}
	return d.buildRayScene(geometry, instances, previous, nil, slots)
}

func (d *Device) buildRayScene(geometry []RayGeometry, instances []RayInstance, previous *RayScene, reuse, slots []uint32) (*RayScene, error) {
	return d.buildTimedScene(geometry, instances, previous, reuse, slots, nil)
}

// CreateRaySceneTimed records bottom-level construction and top-level
// construction in timestamp pairs 0..1 and 2..3. Supply a fresh timestamp
// query set on this device. Use either reuse (cached) or slots (patched).
// Resolve the queries in a subsequent submission on the same queue.
func (d *Device) CreateRaySceneTimed(geometry []RayGeometry, instances []RayInstance, previous *RayScene, reuse, slots []uint32, queries *QuerySet) (*RayScene, error) {
	if d == nil || d.impl == nil {
		return nil, ErrReleased
	}
	if reuse != nil && slots != nil || queries.Type() != QueryTypeTimestamp || queries.Count() < 4 || queries.impl.Device() != d.impl {
		return nil, errors.New("wgpu: expected four device timestamps and one ray build plan")
	}
	return d.buildTimedScene(geometry, instances, previous, reuse, slots, queries.impl)
}

func (d *Device) buildTimedScene(geometry []RayGeometry, instances []RayInstance, previous *RayScene, reuse, slots []uint32, queries *resource.QuerySet) (*RayScene, error) {
	scene, err := device.BuildRayScene(d.impl, geometry, instances, raySceneImpl(previous), reuse, slots, queries, RayGeometry.unwrap, RayInstance.unwrap)
	if err != nil {
		return nil, err
	}
	return &RayScene{impl: scene}, nil
}
