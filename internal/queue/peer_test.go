//go:build !(js && wasm)

package queue

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/encoder"
	"github.com/trogonengine/gpu/internal/resource"
)

// peerHost is a testHost whose encoders can finish.
type peerHost struct{ *testHost }

type noRecordings struct{}

func (noRecordings) AddEncoder(*encoder.CommandEncoder)    {}
func (noRecordings) RemoveEncoder(*encoder.CommandEncoder) {}
func (noRecordings) AddBuffer(*encoder.CommandBuffer)      {}
func (noRecordings) RemoveBuffer(*encoder.CommandBuffer)   {}

func (peerHost) Recordings() core.EncoderRecordings[*encoder.CommandEncoder, *encoder.CommandBuffer] {
	return noRecordings{}
}

// peerCommands finishes an empty command buffer for one of two queues.
func peerCommands(t *testing.T, host peerHost, async bool) *encoder.CommandBuffer {
	t.Helper()
	coreEncoder, err := host.core.CreateCommandEncoder("peer")
	if err != nil {
		t.Fatal(err)
	}
	cb, err := encoder.NewCommandEncoder(encoder.CommandEncoderInit{Core: coreEncoder, Device: host, Async: async}).Finish()
	if err != nil {
		t.Fatal(err)
	}
	return cb
}

// A ray scene is neither a buffer nor a texture of its group, so the layout
// has to tell the second queue about it.
func TestPeerRefusesRayScene(t *testing.T) {
	plain, _ := newTestHost(t, false)
	host := peerHost{plain}
	second := newTestQueue(host)
	second.peer = &peerState{index: 1}
	for name, c := range map[string]struct {
		entry gputypes.BindGroupLayoutEntry
		want  error
	}{
		"a buffer": {gputypes.BindGroupLayoutEntry{Buffer: &gputypes.BufferBindingLayout{}}, nil},
		"a scene":  {gputypes.BindGroupLayoutEntry{AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}}, ErrPeerResource},
	} {
		group := resource.NewBindGroup(&resource.BindGroupInit{Device: host, Ref: core.NewResourceRef(name, func() {}),
			Layout: resource.NewBindGroupLayout(nil, host, []gputypes.BindGroupLayoutEntry{c.entry})})
		cb := peerCommands(t, host, true)
		cb.SetUsedSetsForTest(nil, nil, map[*resource.BindGroup]struct{}{group: {}})
		if err := second.validatePeer(cb, 0); !errors.Is(err, c.want) {
			t.Errorf("%s: got %v, want %v", name, err, c.want)
		}
	}
}
