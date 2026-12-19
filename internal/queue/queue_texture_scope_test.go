//go:build !rust && !(js && wasm)

package queue

import (
	"testing"

	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/core/track"
	"github.com/trogonengine/gpu/internal/encoder"
	"github.com/trogonengine/gpu/internal/resource"
)

// TestCopyUsageTransitionDrivesBarriers is the queue-internal half of the root
// package's TestCopyCommandTextureScopeDrivesBarriers, ported with the queue
// (ADR-070 S9): a copy's usage in a command buffer's scope must merge into the
// device tracker as one transition and inject a barrier command buffer. The
// root test keeps the scope-shape half (the copy commands populate the scope).
func TestCopyUsageTransitionDrivesBarriers(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		before    track.TextureUses
		copyUsage track.TextureUses
	}{
		{
			name:      "sampled to copy source",
			before:    track.TextureUsesResource,
			copyUsage: track.TextureUsesCopySrc,
		},
		{
			name:      "render target to copy destination",
			before:    track.TextureUsesColorTarget,
			copyUsage: track.TextureUsesCopyDst,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			host, device := newTestHost(t, true)
			q := newTestQueue(host)

			tex := newTestTrackedTexture(t, device, host, tt.name)
			idx := tex.CoreTexture().TrackingData().Index()
			device.Tracker().InsertTexture(idx, tt.before)

			coreEnc, err := device.CreateCommandEncoder("test")
			if err != nil {
				t.Fatalf("CreateCommandEncoder: %v", err)
			}
			coreCB, err := coreEnc.Finish()
			if err != nil {
				t.Fatalf("Finish: %v", err)
			}
			coreCB.TextureScope().AppendSingle(nil, idx, track.TextureSelector{}, tt.copyUsage)

			cb := encoder.NewTestCommandBuffer(coreCB, host)
			cb.SetUsedSetsForTest(nil, map[*resource.Texture]struct{}{tex: {}}, nil)

			probeTracker := core.NewDeviceTracker()
			probeTracker.InsertTexture(idx, tt.before)
			transitions := mergeTextureScopes(probeTracker, []*encoder.CommandBuffer{cb})
			if len(transitions) != 1 {
				t.Fatalf("copy scope produced %d transitions, want 1", len(transitions))
			}
			transition := transitions[0]
			if transition.Index != idx || transition.Usage.From != tt.before || transition.Usage.To != tt.copyUsage {
				t.Fatalf("transition = %+v, want index %d %v -> %v", transition, idx, tt.before, tt.copyUsage)
			}

			barrierCB, err := q.injectBarriers([]*encoder.CommandBuffer{cb})
			if err != nil {
				t.Fatalf("injectBarriers: %v", err)
			}
			if barrierCB == nil {
				t.Fatal("expected copy usage transition to inject a barrier command buffer")
			}
			if got := device.Tracker().TextureUsage(idx); got != tt.copyUsage {
				t.Errorf("tracked usage after injection = %v, want %v", got, tt.copyUsage)
			}
		})
	}
}

func BenchmarkMergeCommandScopes(b *testing.B) {
	host, device := newTestHost(b, true)
	enc, err := device.CreateCommandEncoder("merge")
	if err != nil {
		b.Fatal(err)
	}
	cb, err := enc.Finish()
	if err != nil {
		b.Fatal(err)
	}
	cb.TextureScope().AppendSingle(nil, 1, track.TextureSelector{}, track.TextureUsesCopySrc)
	cb.BufferScope().SetSingle(1, track.BufferUsesCopySrc)
	cmds := []*encoder.CommandBuffer{encoder.NewTestCommandBuffer(cb, host)}
	tracker := device.Tracker()
	for b.Loop() {
		tracker.InsertTexture(1, track.TextureUsesCopyDst)
		tracker.InsertBuffer(1, track.BufferUsesCopyDst)
		if len(mergeTextureScopes(tracker, cmds)) != 1 || len(mergeBufferScopes(tracker, cmds)) != 1 {
			b.Fatal("expected one transition per resource")
		}
	}
}

func TestMergeCommandScopeOrder(t *testing.T) {
	host, device := newTestHost(t, true)
	tracker := device.Tracker()
	indices := []track.TrackerIndex{3, 1, 2}
	cmds := make([]*encoder.CommandBuffer, 0, 2*len(indices))
	for _, idx := range indices {
		enc, err := device.CreateCommandEncoder("merge")
		if err != nil {
			t.Fatal(err)
		}
		cb, err := enc.Finish()
		if err != nil {
			t.Fatal(err)
		}
		tracker.InsertTexture(idx, track.TextureUsesCopyDst)
		tracker.InsertBuffer(idx, track.BufferUsesCopyDst)
		cb.TextureScope().AppendSingle(nil, idx, track.TextureSelector{}, track.TextureUsesCopySrc)
		cb.BufferScope().SetSingle(idx, track.BufferUsesCopySrc)
		cmds = append(cmds, nil, encoder.NewTestCommandBuffer(cb, host))
	}
	textures := mergeTextureScopes(tracker, cmds)
	buffers := mergeBufferScopes(tracker, cmds)
	if len(textures) != len(indices) || len(buffers) != len(indices) {
		t.Fatalf("got %d texture and %d buffer transitions", len(textures), len(buffers))
	}
	for i, idx := range indices {
		if textures[i].Index != idx || buffers[i].Index != idx {
			t.Fatalf("transition %d lost command order", i)
		}
	}
}

func BenchmarkInjectTextureBarrier(b *testing.B) {
	host, device := newTestHost(b, true)
	q := newTestQueue(host)
	tex := newTestTrackedTexture(b, device, host, "copy")
	idx := tex.CoreTexture().TrackingData().Index()
	enc, err := device.CreateCommandEncoder("copy")
	if err != nil {
		b.Fatal(err)
	}
	cb, err := enc.Finish()
	if err != nil {
		b.Fatal(err)
	}
	cb.TextureScope().AppendSingle(nil, idx, track.TextureSelector{}, track.TextureUsesCopySrc)
	cmd := encoder.NewTestCommandBuffer(cb, host)
	cmd.SetUsedSetsForTest(nil, map[*resource.Texture]struct{}{tex: {}}, nil)
	cmds := []*encoder.CommandBuffer{cmd}
	for b.Loop() {
		device.Tracker().InsertTexture(idx, track.TextureUsesCopyDst)
		if barrier, err := q.injectBarriers(cmds); err != nil || barrier == nil {
			b.Fatalf("barrier = %v, err = %v", barrier, err)
		}
		q.transits = q.transits[:0]
	}
}
