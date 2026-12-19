//go:build !rust && !(js && wasm)

package wgpu

import "testing"

func BenchmarkPassAttachments(b *testing.B) {
	desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, 4)}
	for b.Loop() {
		encoderRenderPassDescriptor(&desc)
	}
}

func TestAttachmentConversionOrder(t *testing.T) {
	if got := encoderRenderPassDescriptor(&RenderPassDescriptor{}); got.ColorAttachments != nil {
		t.Fatal("empty pass acquired attachments")
	}
	slices := [4]uint32{5, 3, 11, 1}
	desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, len(slices))}
	for i := range slices {
		desc.ColorAttachments[i].DepthSlice = &slices[i]
	}
	out := encoderRenderPassDescriptor(&desc)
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
