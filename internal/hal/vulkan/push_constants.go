//go:build !(js && wasm)

package vulkan

import (
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// SetPushConstants writes push constants with vkCmdPushConstants. The
// values belong to the command buffer, not the pass, and survive pipeline
// binds whose layouts declare the same ranges.
func (e *RenderPassEncoder) SetPushConstants(layout hal.PipelineLayout, stages gputypes.ShaderStages, offset uint32, data []byte) {
	l, ok := layout.(*PipelineLayout)
	if !ok || l == nil || e.encoder.active == 0 {
		return
	}
	e.encoder.rec().PushConstants(e.encoder.active, l.handle, shaderStagesToVk(stages), offset, data)
}

// SetPushConstants writes push constants with vkCmdPushConstants.
func (e *ComputePassEncoder) SetPushConstants(layout hal.PipelineLayout, stages gputypes.ShaderStages, offset uint32, data []byte) {
	l, ok := layout.(*PipelineLayout)
	if !ok || l == nil || e.encoder.active == 0 {
		return
	}
	e.encoder.rec().PushConstants(e.encoder.active, l.handle, shaderStagesToVk(stages), offset, data)
}
