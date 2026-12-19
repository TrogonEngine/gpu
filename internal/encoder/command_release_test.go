//go:build !(js && wasm)

package encoder

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/core/track"
)

func TestReleaseDropsUnsubmittedTrackers(t *testing.T) {
	device, _ := newTestCoreDevice(t)
	finish := func() *CommandBuffer {
		enc := newTestCoreEncoder(t, device)
		enc.Mutable().BufferScope().SetSingle(74, track.BufferUsesIndirect)
		enc.Mutable().TextureScope().AppendSingle(nil, 93, track.TextureSelector{}, track.TextureUsesColorTarget)
		raw, err := enc.Finish()
		if err != nil {
			t.Fatal(err)
		}
		return NewTestCommandBuffer(raw, nil)
	}
	first := finish()
	first.Release()
	if first.Core().BufferScope() != nil || first.Core().TextureScope() != nil {
		t.Fatal("released command buffer retained its trackers")
	}
	next := finish()
	defer next.Release()
	first.Release()
	if !next.Core().BufferScope().IsUsed(74) || !next.Core().TextureScope().IsUsed(93) {
		t.Fatal("double release cleared a live command buffer's usages")
	}
}

func BenchmarkReleaseUnsubmitted(b *testing.B) {
	device := core.NewDevice(testHALDevice{}, nil, 0, gputypes.Limits{}, "release")
	b.Cleanup(device.Destroy)
	b.ReportAllocs()
	for b.Loop() {
		enc, err := device.CreateCommandEncoder("release")
		if err != nil {
			b.Fatal(err)
		}
		raw, err := enc.Finish()
		if err != nil {
			b.Fatal(err)
		}
		NewTestCommandBuffer(raw, nil).Release()
	}
}
