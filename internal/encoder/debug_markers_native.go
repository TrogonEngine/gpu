//go:build !(js && wasm)

package encoder

import (
	"fmt"

	"github.com/trogonengine/gpu/internal/core"
)

// Debug markers (WebGPU GPUDebugCommandsMixin) and occlusion queries
// (GPURenderPassEncoder.beginOcclusionQuery/endOcclusionQuery). Core
// validates them and passes them to the backend; a render bundle records its
// markers and replays them into the pass that executes it.

// PushDebugGroup opens a debug group named label. It must be closed by
// PopDebugGroup before Finish.
func (e *CommandEncoder) PushDebugGroup(label string) {
	if e.released || e.core == nil {
		return
	}
	e.core.PushDebugGroup(label)
}

// PopDebugGroup closes the debug group opened last.
func (e *CommandEncoder) PopDebugGroup() {
	if e.released || e.core == nil {
		return
	}
	e.core.PopDebugGroup()
}

// InsertDebugMarker inserts a debug label.
func (e *CommandEncoder) InsertDebugMarker(label string) {
	if e.released || e.core == nil {
		return
	}
	e.core.InsertDebugMarker(label)
}

// PushDebugGroup opens a debug group named label in the pass. It must be
// closed by PopDebugGroup before End.
func (p *RenderPassEncoder) PushDebugGroup(label string) { p.core.PushDebugGroup(label) }

// PopDebugGroup closes the debug group opened last in the pass.
func (p *RenderPassEncoder) PopDebugGroup() { p.core.PopDebugGroup() }

// InsertDebugMarker inserts a debug label in the pass.
func (p *RenderPassEncoder) InsertDebugMarker(label string) { p.core.InsertDebugMarker(label) }

// BeginOcclusionQuery starts occlusion query index of the pass's
// occlusionQuerySet: until EndOcclusionQuery, the query counts the samples
// of the pass's draws that pass the depth and stencil tests.
func (p *RenderPassEncoder) BeginOcclusionQuery(index uint32) { p.core.BeginOcclusionQuery(index) }

// EndOcclusionQuery ends the active occlusion query.
func (p *RenderPassEncoder) EndOcclusionQuery() { p.core.EndOcclusionQuery() }

// PushDebugGroup opens a debug group named label in the pass. It must be
// closed by PopDebugGroup before End.
func (p *ComputePassEncoder) PushDebugGroup(label string) { p.core.PushDebugGroup(label) }

// PopDebugGroup closes the debug group opened last in the pass.
func (p *ComputePassEncoder) PopDebugGroup() { p.core.PopDebugGroup() }

// InsertDebugMarker inserts a debug label in the pass.
func (p *ComputePassEncoder) InsertDebugMarker(label string) { p.core.InsertDebugMarker(label) }

// PushDebugGroup records the opening of a debug group named label. It must
// be closed by PopDebugGroup before Finish.
func (e *RenderBundleEncoder) PushDebugGroup(label string) {
	e.record(bundleCommand{kind: bundlePushDebugGroup, label: label})
}

// PopDebugGroup records the closing of the debug group opened last.
func (e *RenderBundleEncoder) PopDebugGroup() {
	e.record(bundleCommand{kind: bundlePopDebugGroup})
}

// InsertDebugMarker records a debug label.
func (e *RenderBundleEncoder) InsertDebugMarker(label string) {
	e.record(bundleCommand{kind: bundleInsertDebugMarker, label: label})
}

// debugCommand validates a debug marker command of a bundle and keeps it in
// the resolved list: groups must be balanced within the bundle (WebGPU
// GPURenderBundleEncoder.finish: the debug group stack must be empty).
func (s *bundleState) debugCommand(cmd *bundleCommand) error {
	switch cmd.kind {
	case bundlePushDebugGroup:
		s.debugGroups++
	case bundlePopDebugGroup:
		if s.debugGroups == 0 {
			return fmt.Errorf("PopDebugGroup: %w", core.ErrDebugGroupUnderflow)
		}
		s.debugGroups--
	}
	s.commands = append(s.commands, bundleCommand{kind: cmd.kind, label: cmd.label})
	return nil
}

// checkDebugGroups returns the error of a bundle finished with debug groups
// still open.
func (s *bundleState) checkDebugGroups() error {
	if s.debugGroups != 0 {
		return fmt.Errorf("%d group(s) not popped: %w", s.debugGroups, core.ErrDebugGroupOpen)
	}
	return nil
}
