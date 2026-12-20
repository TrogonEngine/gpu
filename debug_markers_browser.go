//go:build js && wasm

package wgpu

// Debug markers (WebGPU GPUDebugCommandsMixin) on the browser, which
// validates them: a pop without an open group, or groups left open, is a
// validation error the browser reports.

// PushDebugGroup opens a debug group named label.
func (e *CommandEncoder) PushDebugGroup(label string) { e.impl.PushDebugGroup(label) }

// PopDebugGroup closes the debug group opened last.
func (e *CommandEncoder) PopDebugGroup() { e.impl.PopDebugGroup() }

// InsertDebugMarker inserts a debug label.
func (e *CommandEncoder) InsertDebugMarker(label string) { e.impl.InsertDebugMarker(label) }

// PushDebugGroup opens a debug group named label in the pass.
func (p *RenderPassEncoder) PushDebugGroup(label string) { p.impl.PushDebugGroup(label) }

// PopDebugGroup closes the debug group opened last in the pass.
func (p *RenderPassEncoder) PopDebugGroup() { p.impl.PopDebugGroup() }

// InsertDebugMarker inserts a debug label in the pass.
func (p *RenderPassEncoder) InsertDebugMarker(label string) { p.impl.InsertDebugMarker(label) }

// PushDebugGroup opens a debug group named label in the pass.
func (p *ComputePassEncoder) PushDebugGroup(label string) { p.impl.PushDebugGroup(label) }

// PopDebugGroup closes the debug group opened last in the pass.
func (p *ComputePassEncoder) PopDebugGroup() { p.impl.PopDebugGroup() }

// InsertDebugMarker inserts a debug label in the pass.
func (p *ComputePassEncoder) InsertDebugMarker(label string) { p.impl.InsertDebugMarker(label) }
