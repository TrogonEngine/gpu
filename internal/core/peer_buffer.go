//go:build !(js && wasm)

package core

import (
	"fmt"
	"sync/atomic"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/nativefeature"
)

// PeerUse keeps the last submission of each queue that used a buffer: the
// device's queue first, and the one of nativefeature.AsyncCompute second.
// The lock that orders the submissions of the two queues guards it.
type PeerUse struct {
	Last [2]uint64
}

// A mapping waits for one queue, and an acceleration structure build does
// not list its input buffers for a submission to look at.
const peerForbidden = gputypes.BufferUsageMapRead | gputypes.BufferUsageMapWrite |
	gputypes.BufferUsageBlasInput | gputypes.BufferUsageTlasInput | gputypes.BufferUsageAccelerationStructureScratch

// CreatePeerBuffer is CreateBuffer for a buffer that both queues of a device
// with nativefeature.AsyncCompute may use.
func (d *Device) CreatePeerBuffer(desc *gputypes.BufferDescriptor) (*Buffer, error) {
	if d != nil {
		if err := RequireFeature(d.Features, nativefeature.AsyncCompute, "CreateBuffer"); err != nil {
			return nil, err
		}
	}
	if desc != nil && (desc.MappedAtCreation || desc.Usage&peerForbidden != 0) {
		return nil, fmt.Errorf("wgpu: buffer %q: a buffer for two queues cannot be mapped or be input of an acceleration structure", desc.Label)
	}
	b, err := d.createBuffer(desc, true)
	if err != nil {
		return nil, err
	}
	b.Peers = new(PeerUse)
	atomic.StoreUint32(&d.peers, 1)
	return b, nil
}

// HasPeerBuffers reports whether the device ever made such a buffer. Until
// then its queues have nothing to order, and submissions skip the search.
func (d *Device) HasPeerBuffers() bool { return atomic.LoadUint32(&d.peers) != 0 }

// ErrNoAsyncQueue is the error of an encoder for a second queue that the
// device was opened without.
func ErrNoAsyncQueue() error {
	return NewFeatureError("CreateCommandEncoder", nativefeature.Name(nativefeature.AsyncCompute))
}
