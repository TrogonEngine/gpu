//go:build !(js && wasm)

package queue

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/encoder"
	"github.com/trogonengine/gpu/internal/hal"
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

// peerQueue counts its submissions and keeps what each one waited for.
type peerQueue struct {
	testHALQueue
	after []uint64
}

func (q *peerQueue) Submit(list []hal.CommandBuffer) (uint64, error) { return q.SubmitAfter(list, 0) }

func (q *peerQueue) SubmitAfter(_ []hal.CommandBuffer, after uint64) (uint64, error) {
	q.after = append(q.after, after)
	return uint64(len(q.after)), nil
}

// Queries written on one queue and resolved on the other share no buffer, but
// the copy must not run before the times are there.
func TestPeerOrdersQuerySets(t *testing.T) {
	plain, _ := newTestHost(t, false)
	host := peerHost{plain}
	host.core = core.NewDevice(host.raw, nil, gputypes.Features(core.AsyncCompute), gputypes.Limits{}, "peers")
	t.Cleanup(host.core.Destroy)
	var raw [2]peerQueue
	link := new(peerLink)
	var queues [2]*Queue
	for i := range queues {
		queues[i] = New(&raw[i], nil)
		queues[i].SetDevice(host)
		queues[i].peer = &peerState{link: link, index: i, hal: &raw[i], tracker: core.NewDeviceTracker()}
	}
	set := func() *resource.QuerySet {
		s := core.NewQuerySet(struct{ hal.QuerySet }{}, host.core, hal.QueryTypeTimestamp, 2, "times")
		s.Ref = core.NewResourceRef("times", func() {})
		return resource.NewQuerySet(s, host)
	}
	shared, other := set(), set()
	for i, step := range []struct {
		queue int
		set   *resource.QuerySet
		after uint64
	}{{0, other, 0}, {1, shared, 0}, {0, other, 0}, {0, shared, 1}, {1, shared, 3}, {1, shared, 0}, {0, shared, 3}} {
		cb := peerCommands(t, host, step.queue == 1)
		cb.SetUsedQuerySetsForTest(map[*resource.QuerySet]struct{}{step.set: {}})
		if _, err := queues[step.queue].Submit([]*encoder.CommandBuffer{cb}); err != nil {
			t.Fatal(err)
		}
		if waits := raw[step.queue].after; waits[len(waits)-1] != step.after {
			t.Errorf("step %d waits for submission %d of the other queue, want %d", i, waits[len(waits)-1], step.after)
		}
	}
}
