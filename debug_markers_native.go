//go:build !(js && wasm)

package wgpu

// Debug markers (WebGPU GPUDebugCommandsMixin) label commands for GPU
// debuggers such as RenderDoc, PIX and Xcode, and for validation layer
// messages. A group opened by PushDebugGroup must be closed by PopDebugGroup
// on the same encoder, pass or render bundle encoder: a pop without an open
// group, or an encoder finished (pass ended, bundle finished) with groups
// open, is a validation error (ErrDebugGroupUnderflow, ErrDebugGroupOpen)
// that Finish reports. A backend without debug labels records nothing.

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

// BeginOcclusionQuery starts occlusion query index of the pass's
// RenderPassDescriptor.OcclusionQuerySet. Until EndOcclusionQuery, the query
// records whether any sample of the pass's draws passed the depth and stencil
// tests; ResolveQuerySet then writes a uint64 per query, zero when none did.
// Queries cannot nest, and each index is written at most once per pass
// (ErrOcclusionQuery).
func (p *RenderPassEncoder) BeginOcclusionQuery(index uint32) { p.impl.BeginOcclusionQuery(index) }

// EndOcclusionQuery ends the active occlusion query.
func (p *RenderPassEncoder) EndOcclusionQuery() { p.impl.EndOcclusionQuery() }

// PushDebugGroup opens a debug group named label in the pass.
func (p *ComputePassEncoder) PushDebugGroup(label string) { p.impl.PushDebugGroup(label) }

// PopDebugGroup closes the debug group opened last in the pass.
func (p *ComputePassEncoder) PopDebugGroup() { p.impl.PopDebugGroup() }

// InsertDebugMarker inserts a debug label in the pass.
func (p *ComputePassEncoder) InsertDebugMarker(label string) { p.impl.InsertDebugMarker(label) }

// PushDebugGroup records the opening of a debug group named label. A bundle's
// groups must be balanced: Finish fails with ErrDebugGroupOpen otherwise.
func (e *RenderBundleEncoder) PushDebugGroup(label string) { e.impl.PushDebugGroup(label) }

// PopDebugGroup records the closing of the debug group opened last.
func (e *RenderBundleEncoder) PopDebugGroup() { e.impl.PopDebugGroup() }

// InsertDebugMarker records a debug label.
func (e *RenderBundleEncoder) InsertDebugMarker(label string) { e.impl.InsertDebugMarker(label) }
