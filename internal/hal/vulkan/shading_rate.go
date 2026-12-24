//go:build !(js && wasm)

package vulkan

import (
	"runtime"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
	"github.com/trogonengine/gpu/internal/nativefeature"
)

// nativefeature.VariableRateShading is VK_KHR_fragment_shading_rate with the
// rate of the draw and the one of the attachment. Two properties follow from
// that extension:
//
//   - A pipeline that sets the rate per draw declares it as dynamic state, and
//     dynamic state must be set before every draw. So all pipelines of the
//     device declare it, and each pass begins with 1x1.
//   - The attachment is part of render pass compatibility. A pipeline is
//     therefore made for passes with it or without it.

const (
	extFragmentShadingRate = "VK_KHR_fragment_shading_rate"
	// The attachment is only read. Without the "none" store operation each
	// pass would count as a write to it, and two passes with the same rates
	// would need a barrier between them.
	extLoadStoreOpNone    = "VK_KHR_load_store_op_none"
	extLoadStoreOpNoneEXT = "VK_EXT_load_store_op_none"

	shadingRateTilePixels = 16
)

// shadingRateCombiners say how the rates combine: that of the draw stays as it
// is, since no shader sets one per triangle, and the coarser of it and the
// attachment's counts. Without an attachment the second rate is 1x1.
var shadingRateCombiners = [2]vk.FragmentShadingRateCombinerOpKHR{
	vk.FragmentShadingRateCombinerOpKeepKhr, vk.FragmentShadingRateCombinerOpMaxKhr,
}

// queryShadingRate returns the tile size to use, or zero without support.
func (i *Instance) queryShadingRate(device vk.PhysicalDevice, s *extendedFeatureSupport) (tile vk.Extent2D) {
	if s.apiVersion < vkMakeVersion(1, 2, 0) || !s.extensions[extFragmentShadingRate] || s.shadingRateExtensions() == nil {
		return tile
	}
	features := vk.PhysicalDeviceFragmentShadingRateFeaturesKHR{SType: vk.StructureTypePhysicalDeviceFragmentShadingRateFeaturesKhr}
	features2 := vk.PhysicalDeviceFeatures2{SType: vk.StructureTypePhysicalDeviceFeatures2, PNext: (*uintptr)(unsafe.Pointer(&features))}
	i.cmds.GetPhysicalDeviceFeatures2(device, &features2)
	props := vk.PhysicalDeviceFragmentShadingRatePropertiesKHR{SType: vk.StructureTypePhysicalDeviceFragmentShadingRatePropertiesKhr}
	props2 := vk.PhysicalDeviceProperties2{SType: vk.StructureTypePhysicalDeviceProperties2, PNext: (*uintptr)(unsafe.Pointer(&props))}
	i.cmds.GetPhysicalDeviceProperties2(device, &props2)
	if features.PipelineFragmentShadingRate == 0 || features.AttachmentFragmentShadingRate == 0 || props.FragmentShadingRateNonTrivialCombinerOps == 0 {
		return tile
	}
	least, most := props.MinFragmentShadingRateAttachmentTexelSize, props.MaxFragmentShadingRateAttachmentTexelSize
	return vk.Extent2D{
		Width:  min(max(shadingRateTilePixels, least.Width), most.Width),
		Height: min(max(shadingRateTilePixels, least.Height), most.Height),
	}
}

// shadingRateExtensions returns the extensions the feature needs, or nil when
// one is missing.
func (s *extendedFeatureSupport) shadingRateExtensions() []string {
	for _, none := range []string{extLoadStoreOpNone, extLoadStoreOpNoneEXT} {
		if s.extensions[none] {
			return []string{extFragmentShadingRate + "\x00", none + "\x00"}
		}
	}
	return nil
}

func (s *extendedFeatureSupport) enabledShadingRateTile(requested gputypes.Features) vk.Extent2D {
	if !requested.Contains(nativefeature.VariableRateShading) {
		return vk.Extent2D{}
	}
	return s.shadingRateTile
}

// ShadingRateTileSize implements hal.ShadingRateDevice.
func (d *Device) ShadingRateTileSize() (width, height uint32) {
	return d.shadingRateTile.Width, d.shadingRateTile.Height
}

// SetShadingRate implements hal.ShadingRateEncoder.
func (e *RenderPassEncoder) SetShadingRate(rate uint8) {
	if !e.begun || e.encoder.device.shadingRateTile.Width == 0 {
		return
	}
	combiners := shadingRateCombiners
	if rate&hal.ShadingRateFixed != 0 {
		combiners[1] = vk.FragmentShadingRateCombinerOpKeepKhr
	}
	e.encoder.rec().SetFragmentShadingRate(e.encoder.active, vk.Extent2D{Width: 1 << (rate >> 2 & 3), Height: 1 << (rate & 3)}, combiners)
}

// createShadingRatePass creates the render pass of l with a shading rate
// attachment behind the others, which only vkCreateRenderPass2 can describe.
func (c *RenderPassCache) createShadingRatePass(key RenderPassKey, l *renderPassLayout) (vk.RenderPass, error) {
	n := l.attachmentCount
	attachments := make([]vk.AttachmentDescription2, n+1)
	for i, a := range l.attachments[:n] {
		attachments[i] = vk.AttachmentDescription2{SType: vk.StructureTypeAttachmentDescription2, Flags: a.Flags, Format: a.Format, Samples: a.Samples,
			LoadOp: a.LoadOp, StoreOp: a.StoreOp, StencilLoadOp: a.StencilLoadOp, StencilStoreOp: a.StencilStoreOp,
			InitialLayout: a.InitialLayout, FinalLayout: a.FinalLayout}
	}
	const layout = vk.ImageLayoutFragmentShadingRateAttachmentOptimalKhr
	attachments[n] = vk.AttachmentDescription2{SType: vk.StructureTypeAttachmentDescription2, Format: vk.FormatR8Uint, Samples: vk.SampleCount1Bit,
		LoadOp: vk.AttachmentLoadOpLoad, StoreOp: vk.AttachmentStoreOpNone, StencilLoadOp: vk.AttachmentLoadOpDontCare,
		StencilStoreOp: vk.AttachmentStoreOpDontCare, InitialLayout: layout, FinalLayout: layout}

	convert := func(r vk.AttachmentReference) vk.AttachmentReference2 {
		return vk.AttachmentReference2{SType: vk.StructureTypeAttachmentReference2, Attachment: r.Attachment, Layout: r.Layout}
	}
	colors, resolves := make([]vk.AttachmentReference2, key.ColorCount), make([]vk.AttachmentReference2, key.ColorCount)
	for i := range colors {
		colors[i], resolves[i] = convert(l.colorRefs[i]), convert(l.resolveRefs[i])
	}
	depth := convert(l.depthRef)
	rates := convert(vk.AttachmentReference{Attachment: uint32(n), Layout: layout})
	info := vk.FragmentShadingRateAttachmentInfoKHR{SType: vk.StructureTypeFragmentShadingRateAttachmentInfoKhr,
		PFragmentShadingRateAttachment: &rates, ShadingRateAttachmentTexelSize: c.rateTile}
	subpass := vk.SubpassDescription2{SType: vk.StructureTypeSubpassDescription2, PipelineBindPoint: vk.PipelineBindPointGraphics, ColorAttachmentCount: uint32(key.ColorCount)}
	if key.ColorCount > 0 {
		subpass.PColorAttachments = &colors[0]
		if l.hasAnyResolve {
			subpass.PResolveAttachments = &resolves[0]
		}
	}
	if l.hasDepth {
		subpass.PDepthStencilAttachment = &depth
	}
	create := vk.RenderPassCreateInfo2{SType: vk.StructureTypeRenderPassCreateInfo2, AttachmentCount: uint32(len(attachments)),
		PAttachments: &attachments[0], SubpassCount: 1, PSubpasses: &subpass}
	// PNext is a uintptr to the collector: pin what it names, and what that
	// names in turn.
	var pinner runtime.Pinner
	defer pinner.Unpin()
	pinner.Pin(&rates)
	pinner.Pin(&info)
	subpass.PNext = (*uintptr)(unsafe.Pointer(&info))

	var pass vk.RenderPass
	if result := c.cmds.CreateRenderPass2(c.device, &create, nil, &pass); result != vk.Success {
		return 0, &vkError{code: result, op: "vkCreateRenderPass2"}
	}
	if pass == 0 {
		return 0, &vkError{code: -1, op: "vkCreateRenderPass2 returned NULL handle"}
	}
	c.setObjectName(vk.ObjectTypeRenderPass, uint64(pass), "RenderPass(shading rate)")
	return pass, nil
}
