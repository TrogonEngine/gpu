//go:build !(js && wasm)

package core

import (
	"errors"
	"fmt"

	"github.com/trogonengine/gpu/internal/hal"
)

// Occlusion query errors (WebGPU GPURenderPassEncoder.beginOcclusionQuery and
// endOcclusionQuery).
var (
	// ErrOcclusionQuery is the error of an occlusion query command that breaks
	// the WebGPU rules: no occlusion query set in the pass, an index out of
	// range or already used in the pass, a nested query, an end without a
	// query, or a pass ended with a query active.
	ErrOcclusionQuery = errors.New("wgpu: invalid occlusion query")
)

// ValidateOcclusionQuerySet validates the occlusionQuerySet of a render pass
// descriptor on device: a live occlusion query set of the same device. pass
// names the operation in errors.
func ValidateOcclusionQuerySet(device *Device, querySet *QuerySet, pass string) error {
	if querySet.IsDestroyed() {
		return fmt.Errorf("%s: occlusionQuerySet %q is destroyed", pass, querySet.label)
	}
	if querySet.device != device {
		return fmt.Errorf("%s: occlusionQuerySet %q belongs to another device", pass, querySet.label)
	}
	if querySet.queryType != hal.QueryTypeOcclusion {
		return fmt.Errorf("%s: occlusionQuerySet %q is not an occlusion query set", pass, querySet.label)
	}
	return nil
}

// occlusionState is the occlusion query state of a render pass.
type occlusionState struct {
	// set is the pass's occlusionQuerySet, nil when it has none.
	set *QuerySet
	// active is true between BeginOcclusionQuery and EndOcclusionQuery;
	// index is then the query being written.
	active bool
	index  uint32
	// used has bit i set once query i was begun in the pass: each query
	// may be written once per pass.
	used []uint64
}

// begin validates BeginOcclusionQuery(index) and marks the query used.
func (s *occlusionState) begin(index uint32) error {
	if s.set == nil {
		return fmt.Errorf("RenderPass.BeginOcclusionQuery: the pass has no occlusionQuerySet: %w", ErrOcclusionQuery)
	}
	if s.active {
		return fmt.Errorf("RenderPass.BeginOcclusionQuery(%d): query %d is still active: %w", index, s.index, ErrOcclusionQuery)
	}
	if index >= s.set.count {
		return fmt.Errorf("RenderPass.BeginOcclusionQuery(%d): index out of range for query set %q of %d queries: %w",
			index, s.set.label, s.set.count, ErrOcclusionQuery)
	}
	if s.used == nil {
		s.used = make([]uint64, (s.set.count+63)/64)
	}
	word, bit := index/64, uint64(1)<<(index%64)
	if s.used[word]&bit != 0 {
		return fmt.Errorf("RenderPass.BeginOcclusionQuery(%d): query already written in this pass: %w", index, ErrOcclusionQuery)
	}
	s.used[word] |= bit
	s.active, s.index = true, index
	return nil
}

// end validates EndOcclusionQuery and returns the index of the query it ends.
func (s *occlusionState) end() (uint32, error) {
	if !s.active {
		return 0, fmt.Errorf("RenderPass.EndOcclusionQuery: no occlusion query is active: %w", ErrOcclusionQuery)
	}
	s.active = false
	return s.index, nil
}

// BeginOcclusionQuery starts occlusion query index of the pass's
// occlusionQuerySet. An invalid call invalidates the encoder and records
// nothing.
func (p *CoreRenderPassEncoder) BeginOcclusionQuery(index uint32) {
	if p.ended {
		return
	}
	if err := p.occlusion.begin(index); err != nil {
		p.encoder.SetError(err)
		return
	}
	if p.raw != nil {
		p.raw.BeginOcclusionQuery(index)
	}
}

// EndOcclusionQuery ends the active occlusion query. Without one it
// invalidates the encoder.
func (p *CoreRenderPassEncoder) EndOcclusionQuery() {
	if p.ended {
		return
	}
	index, err := p.occlusion.end()
	if err != nil {
		p.encoder.SetError(err)
		return
	}
	if p.raw != nil {
		p.raw.EndOcclusionQuery(index)
	}
}

// OcclusionQuerySet returns the pass's occlusionQuerySet, nil when it has
// none.
func (p *CoreRenderPassEncoder) OcclusionQuerySet() *QuerySet {
	return p.occlusion.set
}

// endPassChecks is the validation of a render pass's end: an occlusion query
// or debug groups still open are closed on the backend, so its encoder stays
// consistent, and reported as an error.
func (p *CoreRenderPassEncoder) endPassChecks() error {
	var errs []error
	if p.occlusion.active {
		index, _ := p.occlusion.end()
		if p.raw != nil {
			p.raw.EndOcclusionQuery(index)
		}
		errs = append(errs, fmt.Errorf("RenderPass.End: occlusion query %d is still active: %w", index, ErrOcclusionQuery))
	}
	var end func()
	if p.raw != nil {
		end = p.raw.EndDebugMarker
	}
	if err := closeDebugGroups(&p.debugGroups, end, "RenderPass.End"); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}
