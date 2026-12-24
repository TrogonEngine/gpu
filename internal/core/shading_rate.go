//go:build !(js && wasm)

package core

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/nativefeature"
)

// ShadingRateTileSize returns the pixels that a texel of a shading rate
// texture covers, or zeros without nativefeature.VariableRateShading.
func (d *Device) ShadingRateTileSize() (width, height uint32) {
	if !d.Features.Contains(nativefeature.VariableRateShading) {
		return 0, 0
	}
	guard := d.snatchLock.Read()
	defer guard.Release()
	if raw := d.Raw(guard); raw != nil {
		if rates, ok := raw.(hal.ShadingRateDevice); ok {
			return rates.ShadingRateTileSize()
		}
	}
	return 0, 0
}

// validateShadingRateTexture checks the usage of a texture that holds shading
// rates.
func validateShadingRateTexture(format gputypes.TextureFormat, usage gputypes.TextureUsage, features gputypes.Features) error {
	if !usage.Contains(nativefeature.TextureUsageShadingRate) {
		return nil
	}
	if err := RequireFeature(features, nativefeature.VariableRateShading, "CreateTexture"); err != nil {
		return err
	}
	if format != gputypes.TextureFormatR8Uint {
		return fmt.Errorf("CreateTexture: a shading rate texture has the format r8uint, not %s", format)
	}
	return nil
}

// validateShadingRateAttachment checks the shading rate view of a pass against
// the device and the size of the other attachments.
func (d *Device) validateShadingRateAttachment(desc *RenderPassDescriptor) error {
	view := desc.ShadingRate
	if view == nil {
		return nil
	}
	if err := RequireFeature(d.Features, nativefeature.VariableRateShading, "BeginRenderPass"); err != nil {
		return err
	}
	tex := view.Parent
	if tex == nil {
		return fmt.Errorf("render pass %q: the shading rate view has no texture", desc.Label)
	}
	if !tex.Usage().Contains(nativefeature.TextureUsageShadingRate) || tex.SampleCount() != 1 ||
		view.Dimension != gputypes.TextureViewDimension2D || max(view.MipLevelCount, 1) != 1 || max(view.ArrayLayerCount, 1) != 1 {
		return fmt.Errorf("render pass %q: the shading rate view must be 2D, with one mip level, of a single-sampled texture with TextureUsageShadingRate", desc.Label)
	}
	var pass gputypes.Extent3D
	for i := range desc.ColorAttachments {
		if v := desc.ColorAttachments[i].View; v != nil && v.Parent != nil {
			pass = renderExtent(v)
		}
	}
	if ds := desc.DepthStencilAttachment; ds != nil && ds.View != nil && ds.View.Parent != nil {
		pass = renderExtent(ds.View)
	}
	tileW, tileH := d.ShadingRateTileSize()
	if tileW == 0 || tileH == 0 {
		return fmt.Errorf("render pass %q: the device has no shading rate tiles", desc.Label)
	}
	if size := renderExtent(view); uint64(size.Width)*uint64(tileW) < uint64(pass.Width) || uint64(size.Height)*uint64(tileH) < uint64(pass.Height) {
		return fmt.Errorf("render pass %q: %dx%d shading rates of %dx%d pixels do not cover %dx%d pixels", desc.Label,
			size.Width, size.Height, tileW, tileH, pass.Width, pass.Height)
	}
	return nil
}

// SetShadingRate sets the rate of the draws that follow. The caller has
// checked it (ValidateShadingRate).
func (p *CoreRenderPassEncoder) SetShadingRate(rate uint8) {
	if p.ended || p.raw == nil {
		return
	}
	if raw, ok := p.raw.(hal.ShadingRateEncoder); ok {
		raw.SetShadingRate(rate)
	}
}

// ValidateShadingRate checks the rate of a draw.
func ValidateShadingRate(rate uint8, features gputypes.Features) error {
	if err := RequireFeature(features, nativefeature.VariableRateShading, "SetShadingRate"); err != nil {
		return err
	}
	switch rate &^ hal.ShadingRateFixed {
	case 0, 1, 4, 5, 6, 9, 10:
		return nil
	}
	return fmt.Errorf("SetShadingRate: %d is not a shading rate", rate)
}
