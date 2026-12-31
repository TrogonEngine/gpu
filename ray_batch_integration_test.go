//go:build integration && !(js && wasm)

package wgpu_test

import (
	gw "github.com/trogonengine/gpu"
	"math"
	"testing"
)

func TestRayPipelineBatch(t *testing.T) {
	forEachRayQueryDevice(t, func(t *testing.T, d *gw.Device) {
		if !d.SupportsRayPipeline() {
			t.Skip("no dedicated pipeline")
		}
		g := gw.RayGeometry{Vertices: [][3]float32{{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}, {2, -1, 0}, {4, -1, 0}, {3, 1, 0}}}
		instance := func(z float32, id uint32) gw.RayInstance {
			return gw.RayInstance{CustomData: id, Transform: [12]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, z}}
		}
		scene, err := d.CreateRayScene([]gw.RayGeometry{g}, []gw.RayInstance{instance(4, 82), instance(2, 37)})
		if err != nil {
			t.Fatal(err)
		}
		defer scene.Release()
		rays := [][8]float32{{0, 0, 0, 0, 0, 0, 1, 5}, {3, 0, 0, 3, 0, 0, 1, 5}, {0, 0, 0, 0, 0, 0, 1, 1}, {8, 0, 0, 0, 0, 0, 1, 20}, {0, 0, 5, 0, 0, 0, -2, 4}}
		miss := [4]uint32{^uint32(0), ^uint32(0), 0, ^uint32(0)}
		want := [][4]uint32{{37, 0, math.Float32bits(2), 1}, {82, 1, math.Float32bits(4), 0}, miss, miss, {82, 0, math.Float32bits(0.5), 0}}
		for range 2 {
			hits, err := d.TraceRays(scene, rays)
			if err != nil {
				t.Fatal(err)
			}
			if len(hits) != len(want) {
				t.Fatal(hits)
			}
			for i, h := range hits {
				if h != want[i] {
					t.Errorf("ray %d: got %v want %v", i, h, want[i])
				}
			}
		}
		scene.Release()
		if _, err = d.TraceRays(scene, rays); err == nil {
			t.Error("accepted released scene")
		}
	})
}
