//go:build !(js && wasm)

package device

import (
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/encoder"
	"github.com/trogonengine/gpu/internal/queue"
)

// SetAsyncQueue gives the device its second queue, whose encoders come from
// pool. The adapter calls it while it makes the device.
func (d *Device) SetAsyncQueue(q *queue.Queue, pool *encoder.Pool) { d.async, d.asyncPool = q, pool }

// AsyncQueue returns the second queue, or nil.
func (d *Device) AsyncQueue() *queue.Queue { return d.async }

// CreateAsyncEncoder creates a command encoder for the second queue.
func (d *Device) CreateAsyncEncoder(label string) (*encoder.CommandEncoder, error) {
	d = orZero(d)
	if d.released.Load() {
		return nil, core.ErrReleased
	}
	if d.asyncPool == nil {
		return nil, core.ErrNoAsyncQueue()
	}
	return d.createCommandEncoder(label, d.asyncPool, true)
}

// asyncHost is the device as the encoders of the second queue see it: they
// go back to that queue's pool.
type asyncHost struct {
	*Device
	pool *encoder.Pool
}

func (h asyncHost) EncoderPool() core.HalEncoderPool { return h.pool }

func (d *Device) encoderHost(async bool) encoder.DeviceHost {
	if async {
		return asyncHost{d, d.asyncPool}
	}
	return d
}
