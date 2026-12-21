//go:build !(js && wasm)

package encoder

import (
	"fmt"
	"math"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/pipeline"
)

// pushConstantSetter is the backend pass a pass writes push constants to:
// hal.RenderPassEncoder or hal.ComputePassEncoder.
type pushConstantSetter interface {
	SetPushConstants(layout hal.PipelineLayout, stages gputypes.ShaderStages, offset uint32, data []byte)
}

// pushConstantState tracks a pass's push constants: the layout of the bound
// pipeline and a copy of every value set since it was bound, to write them
// again on a new backend pass (the compute pass's indirect validation). A
// pass holds it behind a pointer, allocated by the first pipeline with push
// constants, so passes without any stay as small as before; every method
// takes a nil state as one without a layout.
type pushConstantState struct {
	layout *core.PushConstantLayout
	data   []byte
}

// setPushConstantLayout makes layout current. A pipeline whose layout differs from the
// last one starts with every push constant zero, written to raw (which may
// be nil): Vulkan leaves them undefined, and Rust wgpu-core clears them the
// same way (compute_nonoverlapping_ranges and set_push_constants with
// zeros in set_pipeline).
func setPushConstantLayout(state **pushConstantState, raw pushConstantSetter, layout *core.PushConstantLayout) {
	s := *state
	if s == nil {
		if layout == nil {
			return
		}
		s = new(pushConstantState)
		*state = s
	}
	if layout == s.layout {
		return
	}
	s.layout = layout
	n := int(layout.Size())
	if cap(s.data) < n {
		s.data = make([]byte, n)
	}
	s.data = s.data[:n]
	clear(s.data)
	s.replay(raw)
}

// replay writes every push constant of the current layout to raw.
func (s *pushConstantState) replay(raw pushConstantSetter) {
	if s == nil || raw == nil || s.layout == nil || s.layout.HAL() == nil {
		return
	}
	for _, span := range s.layout.Spans() {
		raw.SetPushConstants(s.layout.HAL(), span.Stages, span.Offset, s.data[span.Offset:span.Offset+span.Size])
	}
}

// reset forgets the layout: the next pipeline clears the push constants.
func (s *pushConstantState) reset() {
	if s != nil {
		s.layout = nil
	}
}

// set validates an upload against the current layout, keeps its values and
// writes them to raw (which may be nil).
func (s *pushConstantState) set(raw pushConstantSetter, features gputypes.Features, pipelineSet bool, stages gputypes.ShaderStages, offset uint32, data []byte) error {
	if err := checkPushConstantCall(features, pipelineSet, len(data)); err != nil {
		return err
	}
	var layout *core.PushConstantLayout
	if s != nil {
		layout = s.layout
	}
	if err := layout.ValidateUpload(stages, offset, uint32(len(data))); err != nil { //nolint:gosec // bounded by checkPushConstantCall
		return err
	}
	if len(data) == 0 || layout == nil {
		return nil
	}
	copy(s.data[offset:], data)
	if raw != nil && s.layout.HAL() != nil {
		raw.SetPushConstants(s.layout.HAL(), stages, offset, data)
	}
	return nil
}

// checkPushConstantCall checks what every SetPushConstants needs before its
// ranges are looked at: the feature, a pipeline and a size that fits uint32.
func checkPushConstantCall(features gputypes.Features, pipelineSet bool, size int) error {
	if err := core.RequireFeature(features, gputypes.FeaturePushConstants, "SetPushConstants"); err != nil {
		return err
	}
	if !pipelineSet {
		return fmt.Errorf("%w: no pipeline set (call SetPipeline first)", core.ErrPushConstantUpload)
	}
	if size < 0 || int64(size) > math.MaxUint32 {
		return fmt.Errorf("%w: %d bytes", core.ErrPushConstantUpload, size)
	}
	return nil
}

// SetPushConstants writes data at byte offset of the push constants that
// stages see (FeaturePushConstants). The current pipeline's layout must
// declare ranges that hold the bytes for exactly these stages; offset and
// len(data) are multiples of 4. The values stay set until a pipeline with
// another pipeline layout is set, which starts with zeros.
// Matches Rust wgpu-core RenderPass set_push_constants.
func (p *RenderPassEncoder) SetPushConstants(stages gputypes.ShaderStages, offset uint32, data []byte) {
	if err := p.pushConstants.set(p.core.RawPass(), p.core.Device().Features, p.pipelineSet, stages, offset, data); err != nil {
		p.encoder.SetError(fmt.Errorf("wgpu: RenderPass.SetPushConstants: %w", err))
	}
}

// SetPushConstants writes data at byte offset of the compute stage's push
// constants (FeaturePushConstants); see RenderPassEncoder.SetPushConstants.
// Matches Rust wgpu-core ComputePass set_push_constants.
func (p *ComputePassEncoder) SetPushConstants(offset uint32, data []byte) {
	if err := p.pushConstants.set(p.core.RawPass(), p.core.Device().Features, p.pipelineSet, gputypes.ShaderStageCompute, offset, data); err != nil {
		p.encoder.SetError(fmt.Errorf("wgpu: ComputePass.SetPushConstants: %w", err))
	}
}

// SetPushConstants records a push constant upload; Finish validates it
// against the pipeline set before it, as RenderPassEncoder.SetPushConstants
// does. The bundle keeps its own copy of data.
func (e *RenderBundleEncoder) SetPushConstants(stages gputypes.ShaderStages, offset uint32, data []byte) {
	e.record(bundleCommand{kind: bundleSetPushConstants, slot: offset, push: &bundlePushConstants{stages: stages, data: append([]byte(nil), data...)}})
}

// setPushConstants validates a recorded upload against the bundle's
// pipeline. Matches Rust wgpu-core bundle.rs set_push_constant.
func (s *bundleState) setPushConstants(cmd *bundleCommand) error {
	if err := checkPushConstantCall(s.device.Core().Features, s.pipeline != nil, len(cmd.push.data)); err != nil {
		return fmt.Errorf("SetPushConstants: %w", err)
	}
	if err := s.pipeline.PushConstants().ValidateUpload(cmd.push.stages, cmd.slot, uint32(len(cmd.push.data))); err != nil { //nolint:gosec // bounded by checkPushConstantCall
		return fmt.Errorf("SetPushConstants: %w", err)
	}
	if len(cmd.push.data) == 0 {
		return nil
	}
	resolved := *cmd
	resolved.pipeline = s.pipeline
	s.commands = append(s.commands, resolved)
	return nil
}

// clearPushConstants appends the commands that zero the push constants of
// pl's layout, when it differs from the layout of the bundle's previous
// pipeline (or the bundle had none: the pass's values are not inherited).
func (s *bundleState) clearPushConstants(pl, previous *pipeline.RenderPipeline) {
	layout := pl.PushConstants()
	if layout == nil || (previous != nil && previous.PushConstants() == layout) {
		return
	}
	for _, span := range layout.Spans() {
		s.commands = append(s.commands, bundleCommand{
			kind:     bundleSetPushConstants,
			pipeline: pl,
			slot:     span.Offset,
			push:     &bundlePushConstants{stages: span.Stages, data: make([]byte, span.Size)},
		})
	}
}
