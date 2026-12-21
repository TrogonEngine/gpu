//go:build !(js && wasm)

package noop

import (
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// SetPushConstants is a no-op.
func (r *RenderPassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, _ uint32, _ []byte) {
}

// SetPushConstants is a no-op.
func (c *ComputePassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, _ uint32, _ []byte) {
}
