//go:build !(js && wasm)

package encoder

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core/track"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/resource"
)

type scopeTestEncoder struct{ testHALCommandEncoder }

// This test only records the usage transitions, without a GPU pass.
func (scopeTestEncoder) BeginComputePass(*hal.ComputePassDescriptor) hal.ComputePassEncoder {
	return nil
}

func TestDispatchScopeTracksBufferAndReadMode(t *testing.T) {
	device, view := newTestCoreDevice(t)
	enc, err := device.CreateCommandEncoderWithHAL(scopeTestEncoder{}, "dispatch scopes")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := enc.BeginComputePass(nil)
	if err != nil {
		t.Fatal(err)
	}
	pass := &ComputePassEncoder{core: raw, encoder: &CommandEncoder{core: enc}}
	usage := gputypes.BufferUsageIndirect | gputypes.BufferUsageStorage
	a := newTestResourceBuffer(t, device, view, 64, usage, "a")
	b := newTestResourceBuffer(t, device, view, 64, usage, "b")
	for _, step := range []struct {
		args *resource.Buffer
		read track.BufferUses
	}{
		{a, track.BufferUsesIndirect},
		{a, track.BufferUsesIndirect},
		{b, track.BufferUsesIndirect},
		{b, track.BufferUsesStorageRead},
		{nil, track.BufferUsesNone},
		{a, track.BufferUsesStorageRead},
	} {
		if !pass.flushDispatch("test", step.args, step.read) {
			t.Fatal("scope merge failed")
		}
	}
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	cmd, err := enc.Finish()
	if err != nil {
		t.Fatal(err)
	}
	defer cmd.ReleaseTrackers()
	scope := cmd.BufferScope()
	for _, buf := range []*resource.Buffer{a, b} {
		index := buf.CoreBuffer().TrackingData().Index()
		if scope.StartUsage(index) != track.BufferUsesIndirect || scope.EndUsage(index) != track.BufferUsesStorageRead {
			t.Errorf("buffer %s: tracked %v -> %v, want indirect -> storage read", buf.Label(), scope.StartUsage(index), scope.EndUsage(index))
		}
	}
}
