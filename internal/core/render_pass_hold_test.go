//go:build !(js && wasm)

package core

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core/track"
	"github.com/trogonengine/gpu/internal/hal"
)

// holdingEncoder is a recordingEncoder that can hold render passes
// (hal.RenderPassHolder), as the Vulkan encoder does with its command list.
type holdingEncoder struct {
	*recordingEncoder
	released [][]hal.TextureBarrier
}

func (h *holdingEncoder) CanHoldRenderPass(*hal.RenderPassDescriptor) bool { return true }

func (h *holdingEncoder) BeginRenderPass(desc *hal.RenderPassDescriptor) hal.RenderPassEncoder {
	if desc.Hold {
		h.record("held render pass")
	} else {
		h.record("render pass")
	}
	return mockRenderPassEncoder{}
}

func (h *holdingEncoder) ReleaseRenderPass(_ []hal.BufferBarrier, textures []hal.TextureBarrier) {
	h.record("release")
	h.released = append(h.released, append([]hal.TextureBarrier(nil), textures...))
}

// With an encoder that holds render passes, the barrier a pass's bind group
// needs is handed over when the pass ends, and pass and barrier stay in the
// encoder's one recording: no command buffer of its own for the pass, and no
// transit command buffer (compare
// TestRenderPass_BindGroupTransitionGoesInTransitCommandBuffer).
func TestRenderPass_HeldPassKeepsOneRecording(t *testing.T) {
	device := NewDevice(&mockHALDevice{}, transitionsTestAdapter(), gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")
	hold := &holdingEncoder{recordingEncoder: newRecordingEncoder()}
	enc, err := device.CreateCommandEncoderWithHAL(hold, "hold")
	if err != nil {
		t.Fatalf("CreateCommandEncoderWithHAL: %v", err)
	}
	storage := newPassUsageTestTexture(device, "storage")

	dispatchOnce(t, enc, textureUses(storage, track.TextureUsesStorageWrite))
	for i := 0; i < 3; i++ {
		pass, err := enc.BeginRenderPass(&RenderPassDescriptor{Label: "blit"})
		if err != nil {
			t.Fatalf("BeginRenderPass: %v", err)
		}
		if err := pass.MergeBindGroup(textureUses(storage, track.TextureUsesResource)); err != nil {
			t.Fatalf("MergeBindGroup: %v", err)
		}
		pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		if err := pass.End(); err != nil {
			t.Fatalf("render End: %v", err)
		}
	}
	cb, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if got, want := commandBufferIDs(t, cb), []int{0}; !equalInts(got, want) {
		t.Fatalf("command buffers = %v, want %v", got, want)
	}
	want := []string{"compute pass", "dispatch",
		"held render pass", "release", "held render pass", "release", "held render pass", "release"}
	if got := hold.log[0]; !equalStrings(got, want) {
		t.Errorf("recording = %v, want %v", got, want)
	}
	// Only the first pass changes the texture's usage.
	if len(hold.released) != 3 || len(hold.released[0]) != 1 || len(hold.released[1]) != 0 || len(hold.released[2]) != 0 {
		t.Fatalf("released barriers per pass = %v, want one, then none", hold.released)
	}
	b := hold.released[0][0]
	if b.Texture != (namedTexture{name: "storage"}) ||
		b.Usage.OldUsage != gputypes.TextureUsageStorageBinding || b.Usage.NewUsage != gputypes.TextureUsageTextureBinding {
		t.Errorf("released barrier = %v %v -> %v, want storage StorageBinding -> TextureBinding",
			b.Texture, b.Usage.OldUsage, b.Usage.NewUsage)
	}
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
