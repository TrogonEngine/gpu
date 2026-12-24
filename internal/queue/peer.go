//go:build !(js && wasm)

package queue

import (
	"errors"
	"fmt"
	"sync"

	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/encoder"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/pendingwrites"
)

// A device with nativefeature.AsyncCompute has two queues, which are peers.
// The second runs beside the first and counts its own submissions, so it has
// its own tracker, encoder pool and destroy queue: a state or a completed
// index of one queue says nothing about the other.
//
// What ties them together are the buffers made for both, and the query sets.
// Each keeps the last submission of either queue that used it, and a
// submission waits on the GPU for the last one of the other queue that used a
// buffer or a set of its own. A buffer that both queues only read makes them
// wait too, which costs time and is never wrong.

// ErrPeerResource is a resource the second queue cannot use.
var ErrPeerResource = errors.New("wgpu: the second queue uses only buffers created with AsyncCompute")

var errPeerQueue = errors.New("wgpu: the command buffer is for the other queue of the device")

// peerLink is what the two queues share.
type peerLink struct {
	sync.Mutex // held while either queue submits, so that every wait is for work the other has submitted
	queues     [2]*Queue
}

// peerState is a queue's part in the pair.
type peerState struct {
	link   *peerLink
	index  int           // the queue's place in link.queues and core.PeerUse.Last
	hal    hal.PeerQueue // the queue's own
	waited uint64        // the last submission of the other queue that this one waited for

	uses   []*core.PeerUse // of the submission being made
	writes []*core.PeerUse // of the writes since the last submission

	// The second queue's own; nil for the first, which has the device's.
	tracker *core.DeviceTracker
	pool    *encoder.Pool
	destroy *core.DestroyQueue
}

// NewAsync makes the second queue of q's device. q must have its device.
func NewAsync(q *Queue, halQ hal.PeerQueue, halDevice hal.Device, alignments hal.Alignments) (*Queue, *encoder.Pool, error) {
	first, ok := q.hal.(hal.PeerQueue)
	if !ok {
		return nil, nil, fmt.Errorf("wgpu: the device's queue cannot wait for a second one")
	}
	link := new(peerLink)
	tracker, pool := core.NewDeviceTracker(), encoder.NewAsyncPool(halDevice)
	second := New(halQ, pendingwrites.New(halDevice, halQ, pool, tracker, alignments))
	second.device = q.device
	second.peer = &peerState{link: link, index: 1, hal: halQ, tracker: tracker, pool: pool, destroy: core.NewDestroyQueue()}
	q.peer = &peerState{link: link, hal: first}
	link.queues = [2]*Queue{q, second}
	return second, pool, nil
}

// second reports whether q is the second queue of its device.
func (q *Queue) second() bool { return q.peer != nil && q.peer.index == 1 }

func (q *Queue) encoderPool() core.HalEncoderPool {
	if q.second() {
		return q.peer.pool
	}
	return q.device.EncoderPool()
}

func (q *Queue) tracker() *core.DeviceTracker {
	if q.second() {
		return q.peer.tracker
	}
	return q.device.Core().Tracker()
}

// validatePeer checks that the command buffer was made for q and that the
// second queue uses nothing the first one owns.
func (q *Queue) validatePeer(cb *encoder.CommandBuffer, index int) error {
	if cb.Async() != q.second() {
		return fmt.Errorf("wgpu: Submit: command buffer at index %d: %w", index, errPeerQueue)
	}
	if !q.second() {
		return nil
	}
	if len(cb.UsedTextures()) > 0 {
		return fmt.Errorf("wgpu: Submit: command buffer at index %d uses a texture: %w", index, ErrPeerResource)
	}
	for buf := range cb.UsedBuffers() {
		if buf.CoreBuffer() == nil || buf.CoreBuffer().Peers == nil {
			return fmt.Errorf("wgpu: Submit: command buffer at index %d uses buffer %q: %w", index, buf.Label(), ErrPeerResource)
		}
	}
	for group := range cb.UsedBindGroups() {
		if len(group.BoundTextures()) > 0 {
			return fmt.Errorf("wgpu: Submit: command buffer at index %d binds a texture: %w", index, ErrPeerResource)
		}
		// The buffers of a ray scene are the first queue's, and its builds
		// leave no submission to wait for.
		for _, entry := range group.Layout().Entries() {
			if entry.AccelerationStructure != nil {
				return fmt.Errorf("wgpu: Submit: command buffer at index %d binds a ray scene: %w", index, ErrPeerResource)
			}
		}
		for _, buf := range group.BoundBuffers() {
			if buf.CoreBuffer() == nil || buf.CoreBuffer().Peers == nil {
				return fmt.Errorf("wgpu: Submit: command buffer at index %d binds buffer %q: %w", index, buf.Label(), ErrPeerResource)
			}
		}
	}
	return nil
}

// submitHAL submits the list behind the submissions of the other queue it
// depends on. The link is locked.
func (q *Queue) submitHAL(list []hal.CommandBuffer, commandBuffers []*encoder.CommandBuffer) (uint64, error) {
	p := q.peer
	if p == nil || !q.device.Core().HasPeers() {
		return q.hal.Submit(list)
	}
	p.uses = append(p.uses[:0], p.writes...)
	addBuffer := func(b *core.Buffer) {
		if b != nil && b.Peers != nil {
			p.uses = append(p.uses, b.Peers)
		}
	}
	for _, cb := range commandBuffers {
		for buf := range cb.UsedBuffers() {
			addBuffer(buf.CoreBuffer())
		}
		for set := range cb.UsedQuerySets() {
			if set.Core().Peers != nil {
				p.uses = append(p.uses, set.Core().Peers)
			}
		}
		for group := range cb.UsedBindGroups() {
			for _, buf := range group.BoundBuffers() {
				addBuffer(buf.CoreBuffer())
			}
		}
	}
	var after uint64
	for _, use := range p.uses {
		after = max(after, use.Last[1-p.index])
	}
	var index uint64
	var err error
	// A queue's submissions run one after the other, so what one of them
	// waited for is over for all that follow.
	if after > p.waited {
		index, err = p.hal.SubmitAfter(list, after)
	} else {
		index, err = p.hal.Submit(list)
	}
	if err == nil && index != 0 {
		p.waited = max(p.waited, after)
		for _, use := range p.uses {
			use.Last[p.index] = index
		}
		p.writes = p.writes[:0]
	}
	clear(p.uses)
	return index, err
}

// notePeerWrite keeps a write that goes with the next submission.
func (q *Queue) notePeerWrite(b *core.Buffer) {
	if q.peer != nil && b != nil && b.Peers != nil {
		q.peer.writes = append(q.peer.writes, b.Peers)
	}
}

// MaintainPeer frees what the completed submissions of the second queue
// held, and does nothing for the first.
func (q *Queue) MaintainPeer() {
	if q == nil || !q.second() {
		return
	}
	completed := q.hal.PollCompleted()
	q.peer.destroy.Triage(completed)
	q.Maintain(completed)
}

// ReleasePeer lets go of everything the second queue holds. The device is
// idle.
func (q *Queue) ReleasePeer() {
	if q == nil || !q.second() {
		return
	}
	q.Release()
	q.peer.destroy.FlushAll()
	q.peer.pool.Destroy()
}
