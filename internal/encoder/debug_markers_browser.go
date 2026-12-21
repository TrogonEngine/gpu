//go:build js && wasm

package encoder

// Debug markers (WebGPU GPUDebugCommandsMixin) on the browser: the browser
// validates them, as it does the rest of the recording.

// PushDebugGroup opens a debug group named label.
func (e *CommandEncoder) PushDebugGroup(label string) {
	if !e.released {
		e.browser.PushDebugGroup(label)
	}
}

// PopDebugGroup closes the debug group opened last.
func (e *CommandEncoder) PopDebugGroup() {
	if !e.released {
		e.browser.PopDebugGroup()
	}
}

// InsertDebugMarker inserts a debug label.
func (e *CommandEncoder) InsertDebugMarker(label string) {
	if !e.released {
		e.browser.InsertDebugMarker(label)
	}
}

// PushDebugGroup opens a debug group named label in the pass.
func (p *RenderPassEncoder) PushDebugGroup(label string) {
	if !p.released {
		p.browser.PushDebugGroup(label)
	}
}

// PopDebugGroup closes the debug group opened last in the pass.
func (p *RenderPassEncoder) PopDebugGroup() {
	if !p.released {
		p.browser.PopDebugGroup()
	}
}

// InsertDebugMarker inserts a debug label in the pass.
func (p *RenderPassEncoder) InsertDebugMarker(label string) {
	if !p.released {
		p.browser.InsertDebugMarker(label)
	}
}

// PushDebugGroup opens a debug group named label in the pass.
func (p *ComputePassEncoder) PushDebugGroup(label string) {
	if !p.released {
		p.browser.PushDebugGroup(label)
	}
}

// PopDebugGroup closes the debug group opened last in the pass.
func (p *ComputePassEncoder) PopDebugGroup() {
	if !p.released {
		p.browser.PopDebugGroup()
	}
}

// InsertDebugMarker inserts a debug label in the pass.
func (p *ComputePassEncoder) InsertDebugMarker(label string) {
	if !p.released {
		p.browser.InsertDebugMarker(label)
	}
}
