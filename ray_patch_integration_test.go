//go:build integration && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
)

// TestRayScenePatched moves the vertices of a geometry that lives in a GPU
// buffer, and one of its two instances, and traces the scene before and
// after. The patch copies instances between buffers and refits both levels,
// so every buffer changes its use within one command buffer.
func TestRayScenePatched(t *testing.T) { forEachRayQueryDevice(t, testRayScenePatched) }

func testRayScenePatched(t *testing.T, d *gw.Device) {
	vertices, err := d.CreateBuffer(&gw.BufferDescriptor{
		Size: 3 * 16, Usage: gw.BufferUsageStorage | gw.BufferUsageCopyDst | gputypes.BufferUsageBlasInput,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer vertices.Release()
	triangle := func(z float32) {
		t.Helper()
		var data []byte
		for _, p := range [][4]float32{{-3, -3, z}, {3, -3, z}, {0, 3, z}} {
			for _, v := range p {
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
			}
		}
		if err := d.Queue().WriteBuffer(vertices, 0, data); err != nil {
			t.Fatal(err)
		}
	}
	at := func(x, y, z float32) [12]float32 { return [12]float32{1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z} }
	geometry := []gw.RayGeometry{{VertexBuffer: vertices, VertexCount: 3}}

	// The rays start at (5.5, 7.25, -10) and (-50, 0, -10) and go along z.
	check := func(scene *gw.RayScene, name string, first, last [2]float32) {
		t.Helper()
		const stride = 80
		hits := traceMembers(t, d, scene, 3*stride)
		value := func(offset int) float32 {
			return math.Float32frombits(binary.LittleEndian.Uint32(hits[offset:]))
		}
		if got := [2]float32{value(24), value(0)}; got != first {
			t.Errorf("%s: the first ray hits %v, want %v", name, got, first)
		}
		if got := [2]float32{value(2*stride + 24), value(2 * stride)}; got != last {
			t.Errorf("%s: the last ray hits %v, want %v", name, got, last)
		}
	}

	triangle(0)
	scene, err := d.CreateRayScene(geometry, []gw.RayInstance{
		{Transform: at(5.5, 7.25, 0), CustomData: 1},
		{Transform: at(100, 0, 0), CustomData: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer scene.Release()
	check(scene, "built", [2]float32{1, 10}, [2]float32{0, 0})

	moved, err := d.CreateRayScenePatched(make([]gw.RayGeometry, 1), []gw.RayInstance{
		{Transform: at(-50, 0, 4), CustomData: 3},
	}, scene, []uint32{1})
	if err != nil {
		t.Fatal(err)
	}
	defer moved.Release()
	check(moved, "one instance moved", [2]float32{1, 10}, [2]float32{3, 14})

	triangle(2)
	bent, err := d.CreateRayScenePatched(geometry, []gw.RayInstance{
		{Transform: at(5.5, 7.25, 0), CustomData: 4},
		{Transform: at(-50, 0, 4), CustomData: 5},
	}, moved, []uint32{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	defer bent.Release()
	check(bent, "vertices moved", [2]float32{4, 12}, [2]float32{5, 16})
	check(scene, "the first scene again", [2]float32{1, 10}, [2]float32{0, 0})
}
