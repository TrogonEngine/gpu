//go:build js && wasm

package browser

// Debug markers (WebGPU GPUDebugCommandsMixin) of the browser command
// encoder and passes. The browser validates them.

// PushDebugGroup calls pushDebugGroup(label).
func (e *CommandEncoder) PushDebugGroup(label string) { e.ref_.Call("pushDebugGroup", label) }

// PopDebugGroup calls popDebugGroup().
func (e *CommandEncoder) PopDebugGroup() { e.ref_.Call("popDebugGroup") }

// InsertDebugMarker calls insertDebugMarker(label).
func (e *CommandEncoder) InsertDebugMarker(label string) { e.ref_.Call("insertDebugMarker", label) }

// PushDebugGroup calls pushDebugGroup(label).
func (p *RenderPassEncoder) PushDebugGroup(label string) { p.ref_.Call("pushDebugGroup", label) }

// PopDebugGroup calls popDebugGroup().
func (p *RenderPassEncoder) PopDebugGroup() { p.ref_.Call("popDebugGroup") }

// InsertDebugMarker calls insertDebugMarker(label).
func (p *RenderPassEncoder) InsertDebugMarker(label string) { p.ref_.Call("insertDebugMarker", label) }

// PushDebugGroup calls pushDebugGroup(label).
func (p *ComputePassEncoder) PushDebugGroup(label string) { p.ref_.Call("pushDebugGroup", label) }

// PopDebugGroup calls popDebugGroup().
func (p *ComputePassEncoder) PopDebugGroup() { p.ref_.Call("popDebugGroup") }

// InsertDebugMarker calls insertDebugMarker(label).
func (p *ComputePassEncoder) InsertDebugMarker(label string) { p.ref_.Call("insertDebugMarker", label) }
