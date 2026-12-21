//go:build !(js && wasm)

package core

import (
	"errors"
	"fmt"

	"github.com/trogonengine/gpu/internal/hal"
)

// Debug group errors. A debug group is opened by PushDebugGroup and closed by
// PopDebugGroup on the same encoder or pass (WebGPU GPUDebugCommandsMixin).
var (
	// ErrDebugGroupUnderflow is the error of a PopDebugGroup without an open
	// debug group.
	ErrDebugGroupUnderflow = errors.New("wgpu: PopDebugGroup without a matching PushDebugGroup")

	// ErrDebugGroupOpen is the error of a command encoder finished, or a pass
	// ended, with debug groups still open.
	ErrDebugGroupOpen = errors.New("wgpu: debug group still open")
)

// debugGroups counts the open debug groups of an encoder or a pass.
type debugGroups uint32

// pop closes a group. It returns the validation error of a pop without an
// open group, which records nothing (WebGPU popDebugGroup: "this.[[debug_group_stack]]
// must not be empty").
func (d *debugGroups) pop(where string) error {
	if *d == 0 {
		return fmt.Errorf("%s: %w", where, ErrDebugGroupUnderflow)
	}
	*d--
	return nil
}

// open returns the validation error of an encoder or a pass that ends with
// groups still open, or nil.
func (d debugGroups) open(where string) error {
	if d == 0 {
		return nil
	}
	return fmt.Errorf("%s: %d group(s) not popped: %w", where, uint32(d), ErrDebugGroupOpen)
}

// debugCommandLocked returns the HAL encoder that records a debug command on
// the encoder itself, or nil when nothing is to be recorded: the encoder is
// locked by an open pass (which invalidates it, as a copy would), already
// invalid or finished. Caller must hold e.mu.
func (e *CoreCommandEncoder) debugCommandLocked(operation string) hal.CommandEncoder {
	switch e.Status() {
	case CommandEncoderStatusRecording:
	case CommandEncoderStatusLocked:
		e.setError(e.statusError(operation))
		return nil
	default:
		return nil
	}
	guard := e.device.snatchLock.Read()
	defer guard.Release()
	raw, err := e.recordingLocked(guard)
	if err != nil {
		return nil
	}
	// Not cbDirty: a label orders no resource access, so a later render
	// pass may still share the recording, with its transit barriers in a
	// command buffer ahead of it, rather than split it.
	return raw
}

// PushDebugGroup opens a debug group named label on the encoder. The group
// must be closed by PopDebugGroup before Finish.
func (e *CoreCommandEncoder) PushDebugGroup(label string) {
	e.mu.Lock()
	defer e.unlockAndDispatch()
	if raw := e.debugCommandLocked("push debug group"); raw != nil {
		e.debugGroups++
		raw.BeginDebugMarker(label)
	}
}

// PopDebugGroup closes the debug group opened last on the encoder. Without an
// open group it invalidates the encoder.
func (e *CoreCommandEncoder) PopDebugGroup() {
	e.mu.Lock()
	defer e.unlockAndDispatch()
	if e.Status() == CommandEncoderStatusRecording && e.debugGroups == 0 {
		e.setError(e.debugGroups.pop("CommandEncoder.PopDebugGroup"))
		return
	}
	if raw := e.debugCommandLocked("pop debug group"); raw != nil {
		e.debugGroups--
		raw.EndDebugMarker()
	}
}

// InsertDebugMarker inserts a debug label on the encoder.
func (e *CoreCommandEncoder) InsertDebugMarker(label string) {
	e.mu.Lock()
	defer e.unlockAndDispatch()
	if raw := e.debugCommandLocked("insert debug marker"); raw != nil {
		raw.InsertDebugMarker(label)
	}
}

// PushDebugGroup opens a debug group named label in the pass. The group must
// be closed by PopDebugGroup before End.
func (p *CoreRenderPassEncoder) PushDebugGroup(label string) {
	if p.ended {
		return
	}
	p.debugGroups++
	if p.raw != nil {
		p.raw.BeginDebugMarker(label)
	}
}

// PopDebugGroup closes the debug group opened last in the pass. Without an
// open group it invalidates the encoder.
func (p *CoreRenderPassEncoder) PopDebugGroup() {
	if p.ended {
		return
	}
	if err := p.debugGroups.pop("RenderPass.PopDebugGroup"); err != nil {
		p.encoder.SetError(err)
		return
	}
	if p.raw != nil {
		p.raw.EndDebugMarker()
	}
}

// InsertDebugMarker inserts a debug label in the pass.
func (p *CoreRenderPassEncoder) InsertDebugMarker(label string) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.InsertDebugMarker(label)
	}
}

// PushDebugGroup opens a debug group named label in the pass. The group must
// be closed by PopDebugGroup before End.
func (p *CoreComputePassEncoder) PushDebugGroup(label string) {
	if p.ended {
		return
	}
	p.debugGroups++
	p.debugLabels = append(p.debugLabels, label)
	if p.raw != nil {
		p.raw.BeginDebugMarker(label)
	}
}

// PopDebugGroup closes the debug group opened last in the pass. Without an
// open group it invalidates the encoder.
func (p *CoreComputePassEncoder) PopDebugGroup() {
	if p.ended {
		return
	}
	if err := p.debugGroups.pop("ComputePass.PopDebugGroup"); err != nil {
		p.encoder.SetError(err)
		return
	}
	p.debugLabels[len(p.debugLabels)-1] = ""
	p.debugLabels = p.debugLabels[:len(p.debugLabels)-1]
	if p.raw != nil {
		p.raw.EndDebugMarker()
	}
}

// SuspendDebugGroups closes the pass's open debug groups on its HAL pass,
// which is about to end in the middle of the user's pass (indirect dispatch
// validation), so that the backend sees them balanced in every pass encoder.
// ResumeDebugGroups opens them again on the HAL pass that continues it.
func (p *CoreComputePassEncoder) SuspendDebugGroups() {
	if p.raw == nil {
		return
	}
	for range p.debugLabels {
		p.raw.EndDebugMarker()
	}
}

// ResumeDebugGroups opens the pass's debug groups on raw, the HAL pass that
// continues the pass after SuspendDebugGroups.
func (p *CoreComputePassEncoder) ResumeDebugGroups(raw hal.ComputePassEncoder) {
	if raw == nil {
		return
	}
	for _, label := range p.debugLabels {
		raw.BeginDebugMarker(label)
	}
}

// InsertDebugMarker inserts a debug label in the pass.
func (p *CoreComputePassEncoder) InsertDebugMarker(label string) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.InsertDebugMarker(label)
	}
}

// closeDebugGroups is the pass end's check of its debug groups: groups still
// open are closed on the backend, so that its encoder stays balanced, and
// returned as a validation error.
func closeDebugGroups(groups *debugGroups, end func(), where string) error {
	err := groups.open(where)
	for ; *groups > 0; *groups-- {
		if end != nil {
			end()
		}
	}
	return err
}
