//go:build !(js && wasm)

package core

import (
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/noop"
)

type clampedSurface struct {
	noop.Surface
	request       *hal.SurfaceConfiguration
	width, height uint32
}

func (s *clampedSurface) Configure(d hal.Device, cfg *hal.SurfaceConfiguration) error {
	s.request = cfg
	return s.Surface.Configure(d, cfg)
}
func (s *clampedSurface) ActualExtent() (uint32, uint32) { return s.width, s.height }

func TestSurfaceConfiguredExtent(t *testing.T) {
	_, device, _ := newTestSurface(t)
	raw := &clampedSurface{}
	s := NewSurface(raw, "extent")
	defer s.Destroy()
	cfg := testSurfaceConfig()
	for _, size := range [][2]uint32{{640, 480}, {1024, 768}, {0, 0}, {320, 0}} {
		raw.width, raw.height = size[0], size[1]
		if err := s.Configure(device, cfg); err != nil {
			t.Fatal(err)
		}
		got := s.Config()
		if size[0] == 0 || size[1] == 0 {
			size = [2]uint32{800, 600}
		}
		if got.Width != size[0] || got.Height != size[1] || got.Format != cfg.Format {
			t.Fatalf("configured %+v, expected %v", got, size)
		}
		if raw.request.Width != 800 || raw.request.Height != 600 || cfg.Width != 800 || cfg.Height != 600 {
			t.Fatal("modified requested size")
		}
	}
}
