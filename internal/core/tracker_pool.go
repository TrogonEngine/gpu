//go:build !(js && wasm)

package core

import (
	"sync"

	"github.com/trogonengine/gpu/internal/core/track"
)

// Command-buffer trackers are reused across command encoders. Each encoder
// used to allocate a texture and a buffer tracker (eight allocations), and
// grow them up to the tracker index of every resource it touched; a reused
// tracker keeps that storage. A tracker goes back to the pool only from
// CoreCommandBuffer.ReleaseTrackers, after the queue has merged it into the
// device trackers and the spent command buffer has dropped it; Reset empties
// it in time proportional to the resources it tracked. Trackers of command
// buffers that are never submitted are left to the garbage collector.
//
// Reference: wgpu-core keeps no such pool (its trackers are rebuilt per
// command buffer); this mirrors how the HAL encoders themselves are pooled.
var (
	encoderTextureTrackerPool = sync.Pool{
		New: func() any { return track.NewEncoderTextureTracker() },
	}
	encoderBufferTrackerPool = sync.Pool{
		New: func() any { return track.NewEncoderBufferTracker() },
	}
)

// newCommandBufferMutable returns the mutable state of a new command encoder
// with empty trackers taken from the pools.
// Both pools have New and only ever hold their own tracker type.
func newCommandBufferMutable() *CommandBufferMutable {
	return &CommandBufferMutable{
		textureTracker: encoderTextureTrackerPool.Get().(*track.EncoderTextureTracker),
		bufferTracker:  encoderBufferTrackerPool.Get().(*track.EncoderBufferTracker),
	}
}

// recycleTrackers empties m's trackers, returns them to the pools and drops
// m's references to them. The caller guarantees nothing else references them.
func (m *CommandBufferMutable) recycleTrackers() {
	if m == nil {
		return
	}
	if t := m.textureTracker; t != nil {
		m.textureTracker = nil
		t.Reset()
		encoderTextureTrackerPool.Put(t)
	}
	if t := m.bufferTracker; t != nil {
		m.bufferTracker = nil
		t.Reset()
		encoderBufferTrackerPool.Put(t)
	}
}

// Dispatch scratch is private to one compute pass. Only a successfully
// ended pass returns it, after detaching it and dropping all resource refs.
var dispatchScopePool = sync.Pool{New: func() any { return newPassUsageScope() }}

// Render passes reuse one scope per encoder. A successful Finish cannot
// have an active pass, and EndRenderPass already detached the scope and
// cleared its resource references. Never pool a failed or abandoned encoder's scope.
var renderScopePool = sync.Pool{New: func() any {
	return newRenderPassUsageScope(&renderPassAttachmentScope{scope: track.NewTextureUsageScope()})
}}

func (e *CoreCommandEncoder) recycleRenderScopeLocked() {
	if s := e.renderScope; s != nil {
		e.renderScope = nil
		renderScopePool.Put(s)
	}
}
