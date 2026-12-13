//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// BenchmarkTextureViewCreateRelease creates a view of a texture and releases
// it on an idle noop device, as code that makes short-lived views between
// frames does. With submit, an empty Submit runs inside the timer every 1024
// iterations, so destructions that wait for a submission are paid for in the
// measurement too; without it, they are only queued, as for a program that
// does not submit or poll.
func BenchmarkTextureViewCreateRelease(b *testing.B) {
	b.Run("submit", func(b *testing.B) { benchmarkTextureViewCreateRelease(b, true) })
	b.Run("noSubmit", func(b *testing.B) { benchmarkTextureViewCreateRelease(b, false) })
}

func benchmarkTextureViewCreateRelease(b *testing.B, submit bool) {
	b.ReportAllocs()
	dev := newNoopComputeDevice(b)
	queue := dev.Queue()
	texture, err := dev.CreateTexture(&TextureDescriptor{
		Size:          Extent3D{Width: 16, Height: 16, DepthOrArrayLayers: 1},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     gputypes.TextureDimension2D,
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         gputypes.TextureUsageTextureBinding,
	})
	if err != nil {
		b.Fatalf("CreateTexture: %v", err)
	}
	defer texture.Release()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		view, err := dev.CreateTextureView(texture, nil)
		if err != nil {
			b.Fatalf("CreateTextureView: %v", err)
		}
		view.Release()
		if submit && i%1024 == 1023 {
			if _, err := queue.Submit(); err != nil {
				b.Fatalf("Submit: %v", err)
			}
		}
	}
}
