//go:build !(js && wasm)

package wgpu

import (
	"testing"

	"github.com/trogonengine/gpu/internal/encoder"
)

func BenchmarkPassAttachments(b *testing.B) {
	desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, 4)}
	for b.Loop() {
		encoderRenderPassDescriptor(&desc, &encoder.RenderPassDescriptor{})
	}
}

func TestAttachmentConversionOrder(t *testing.T) {
	if got := encoderRenderPassDescriptor(&RenderPassDescriptor{}, &encoder.RenderPassDescriptor{}); got.ColorAttachments != nil {
		t.Fatal("empty pass acquired attachments")
	}
	slices := [4]uint32{5, 3, 11, 1}
	desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, len(slices))}
	for i := range slices {
		desc.ColorAttachments[i].DepthSlice = &slices[i]
	}
	out := encoderRenderPassDescriptor(&desc, &encoder.RenderPassDescriptor{})
	clear(desc.ColorAttachments)
	if len(out.ColorAttachments) != len(slices) {
		t.Fatalf("got %d attachments", len(out.ColorAttachments))
	}
	for i, ca := range out.ColorAttachments {
		if ca.DepthSlice != &slices[i] {
			t.Fatalf("attachment %d lost depth slice", i)
		}
	}
}
