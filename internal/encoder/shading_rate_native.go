//go:build !(js && wasm)

package encoder

import (
	"fmt"

	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/pipeline"
)

// SetShadingRate sets the shading rate of the draws that follow.
func (p *RenderPassEncoder) SetShadingRate(rate uint8) {
	if err := core.ValidateShadingRate(rate, p.core.Device().Features); err != nil {
		p.encoder.SetError(fmt.Errorf("wgpu: RenderPass.%w", err))
		return
	}
	p.core.SetShadingRate(rate)
}

// checkShadingRate refuses a pipeline that is not made for a pass with, or
// without, a shading rate texture: Vulkan calls the two incompatible.
func (p *RenderPassEncoder) checkShadingRate(pl *pipeline.RenderPipeline) {
	if pl == nil {
		return
	}
	if ctx := p.core.PassContext(); ctx != nil && ctx.ShadingRate != pl.ShadingRate() {
		p.encoder.SetError(fmt.Errorf("wgpu: RenderPass.SetPipeline: %w",
			&core.RenderPassCompatibilityError{Kind: core.RenderPassCompatibilityErrorShadingRate, PipelineShadingRate: pl.ShadingRate()}))
	}
}
