//go:build !(js && wasm)

package vulkan

import (
	"fmt"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// The second queue of nativefeature.AsyncCompute comes from a queue family
// that computes and does not draw, which the hardware runs beside the
// graphics family.
//
// Two things order the queues. Buffers that both use are created with
// VK_SHARING_MODE_CONCURRENT, so no family owns them and the specification
// asks for no ownership transfer (Vulkan 1.3, 12.8 "Resource Sharing Mode").
// And every dependency between the queues is a wait on the other queue's
// timeline semaphore (7.4.1): the signal makes everything the submission
// wrote available, and the wait makes it visible to the submission behind it.
// Barriers only ever order work inside one queue.

// asyncFamily returns the family of the second queue: the first one that
// computes and does not draw, whose timestamps count like those of the
// graphics family.
func asyncFamily(families []vk.QueueFamilyProperties) (uint32, bool) {
	for i, f := range families {
		if f.QueueCount > 0 && f.QueueFlags&vk.QueueFlags(vk.QueueComputeBit) != 0 &&
			f.QueueFlags&vk.QueueFlags(vk.QueueGraphicsBit) == 0 && f.TimestampValidBits != 0 {
			return uint32(i), true
		}
	}
	return 0, false
}

func (i *Instance) queueFamilies(device vk.PhysicalDevice) []vk.QueueFamilyProperties {
	var n uint32
	vkGetPhysicalDeviceQueueFamilyProperties(i, device, &n, nil)
	if n == 0 {
		return nil
	}
	families := make([]vk.QueueFamilyProperties, n)
	vkGetPhysicalDeviceQueueFamilyProperties(i, device, &n, &families[0])
	return families[:min(n, uint32(len(families)))]
}

// openAsyncQueue makes the second queue. It has a timeline of its own, and
// relay semaphores of its own that order its submissions among themselves.
func (d *Device) openAsyncQueue(family uint32) error {
	fence, err := initTimelineFence(d.cmds, d.handle)
	if err != nil {
		return err
	}
	relay, err := newRelaySemaphores(d.cmds, d.handle)
	if err != nil {
		fence.destroy(d.cmds, d.handle)
		return err
	}
	q := &Queue{device: d, familyIndex: family, relay: relay, ownFence: fence, peer: d.queue}
	vkGetDeviceQueue(d.cmds, d.handle, family, 0, &q.handle)
	d.queue.peer, d.asyncQueue = q, q
	return nil
}

// fence is the timeline that counts the queue's submissions.
func (q *Queue) fence() *deviceFence {
	if q.ownFence != nil {
		return q.ownFence
	}
	return q.device.timelineFence
}

// SubmitAfter implements hal.PeerQueue.
func (q *Queue) SubmitAfter(commandBuffers []hal.CommandBuffer, after uint64) (uint64, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(commandBuffers) == 0 {
		return 0, nil
	}
	if q.peer == nil || !q.peer.fence().isTimeline {
		return 0, fmt.Errorf("vulkan: SubmitAfter on a device without a second queue")
	}
	handles, err := q.scratch.handles(commandBuffers)
	if err != nil {
		return 0, err
	}
	q.after = after
	defer func() { q.after = 0 }()
	return q.submitLocked(handles, q.activeSwapchains)
}

// shareBuffer lets both queue families use the buffer. families must stay
// in place until vkCreateBuffer returns.
func (d *Device) shareBuffer(info *vk.BufferCreateInfo, families *[2]uint32) error {
	if d.asyncQueue == nil {
		return fmt.Errorf("vulkan: a buffer for two queues on a device with one")
	}
	*families = [2]uint32{d.graphicsFamily, d.asyncQueue.familyIndex}
	info.SharingMode = vk.SharingModeConcurrent
	info.QueueFamilyIndexCount = 2
	info.PQueueFamilyIndices = &families[0]
	return nil
}

// asyncEncoder makes an encoder for the second queue. Command pools belong
// to one family, so it does not come from the device's free pools, and it
// keeps its pool until it is destroyed.
func (d *Device) asyncEncoder(label string) (hal.CommandEncoder, error) {
	if d.asyncQueue == nil {
		return nil, fmt.Errorf("vulkan: an encoder for the second queue on a device with one")
	}
	alloc, err := d.newAllocator(d.asyncQueue.familyIndex)
	if err != nil {
		return nil, err
	}
	return &CommandEncoder{device: d, pool: alloc.pool, label: label, poolManaged: true}, nil
}
