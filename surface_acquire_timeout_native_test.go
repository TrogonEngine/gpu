//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/noop"
	surfacepkg "github.com/trogonengine/gpu/internal/surface"
)

// timeoutSurface is a HAL surface whose next acquires time out.
type timeoutSurface struct {
	noop.Surface
	timeouts int
}

func (s *timeoutSurface) AcquireTexture(fence hal.Fence) (*hal.AcquiredSurfaceTexture, error) {
	if s.timeouts > 0 {
		s.timeouts--
		return nil, hal.ErrTimeout
	}
	return s.Surface.AcquireTexture(fence)
}

// A caller recognizes an acquire timeout through the public API alone, and
// the surface gives its next texture without another Configure.
func TestGetCurrentTextureTimeoutIsErrTimeout(t *testing.T) {
	device := newTestDeviceWithQueue(core.NewDevice(&noop.Device{}, nil, 0, gputypes.DefaultLimits(), t.Name()), nil, &noop.Queue{}, nil)
	defer device.Release()
	surface := &Surface{impl: surfacepkg.New(surfacepkg.Init{
		Core:           core.NewSurface(&timeoutSurface{timeouts: 1}, t.Name()),
		Backend:        gputypes.BackendEmpty,
		SurfaceCreated: true,
	})}
	defer surface.Release()
	if err := surface.Configure(device, &SurfaceConfiguration{
		Width: 1, Height: 1,
		Format:      gputypes.TextureFormatRGBA8Unorm,
		Usage:       gputypes.TextureUsageRenderAttachment,
		PresentMode: gputypes.PresentModeFifo,
	}); err != nil {
		t.Fatalf("Configure: %v", err)
	}

	_, _, err := surface.GetCurrentTexture()
	if !errors.Is(err, ErrTimeout) {
		t.Fatalf("GetCurrentTexture = %v, want ErrTimeout", err)
	}
	for _, other := range []error{ErrSurfaceLost, ErrSurfaceOutdated, ErrDeviceLost} {
		if errors.Is(err, other) {
			t.Errorf("a timeout matches %v", other)
		}
	}
	if _, _, err := surface.GetCurrentTexture(); err != nil {
		t.Errorf("GetCurrentTexture after a timeout: %v", err)
	}
	surface.DiscardTexture()
}
