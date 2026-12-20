//go:build !(js && wasm)

package wgpu

import (
	"testing"

	"github.com/trogonengine/gpu/internal/encoder"
)

func BenchmarkPassAttachments(b *testing.B) {
	desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, 4)}
	b.ReportAllocs()
	for b.Loop() {
		encoderRenderPassDescriptor(&desc, &encoder.RenderPassDescriptor{}, nil)
	}
}

func TestAttachmentConversionOrder(t *testing.T) {
	if got := encoderRenderPassDescriptor(&RenderPassDescriptor{}, &encoder.RenderPassDescriptor{}, nil); got.ColorAttachments != nil {
		t.Fatal("empty pass acquired attachments")
	}
	slices := [4]uint32{5, 3, 11, 1}
	desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, len(slices))}
	for i := range slices {
		desc.ColorAttachments[i].DepthSlice = &slices[i]
	}
	out := encoderRenderPassDescriptor(&desc, &encoder.RenderPassDescriptor{}, nil)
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

// The attachments go into the caller's storage when they fit, and into a new
// slice when they do not.
func TestAttachmentConversionInline(t *testing.T) {
	var pass RenderPassEncoder
	desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, 1)}
	if out := encoderRenderPassDescriptor(&desc, &encoder.RenderPassDescriptor{}, pass.colorOne[:0]); &out.ColorAttachments[0] != &pass.colorOne[0] {
		t.Fatal("a single attachment was not converted in place")
	}
	desc.ColorAttachments = make([]RenderPassColorAttachment, 2)
	if out := encoderRenderPassDescriptor(&desc, &encoder.RenderPassDescriptor{}, pass.colorOne[:0]); len(out.ColorAttachments) != 2 || &out.ColorAttachments[0] == &pass.colorOne[0] {
		t.Fatal("attachments that do not fit were not converted into a new slice")
	}
}
