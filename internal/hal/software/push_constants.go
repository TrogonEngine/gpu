//go:build !(js && wasm)

package software

import (
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// The software backend does not advertise FeaturePushConstants: its SPIR-V
// interpreter has no PushConstant data to point such variables at. Core
// rejects SetPushConstants on a device without the feature, so these are
// never reached through the public API.

// SetPushConstants is a no-op.
func (r *RenderPassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, _ uint32, _ []byte) {
}

// SetPushConstants is a no-op.
func (c *ComputePassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, _ uint32, _ []byte) {
}
