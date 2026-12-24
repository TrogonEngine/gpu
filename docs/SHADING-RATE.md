# Shading rates

With `FeatureVariableRateShading` the fragment shader can run once for a block of up to 4x4 pixels. Coverage and depth keep the full resolution, so edges stay sharp and only the shading gets coarser.

```go
pass.SetShadingRate(wgpu.ShadingRate2x2) // for the draws that follow
```

A render pass can also take a rate for each tile of the screen from a texture:

```go
width, height := device.ShadingRateTileSize() // 16x16 pixels on NVIDIA
rates, err := device.CreateTexture(&wgpu.TextureDescriptor{
	Format: wgpu.TextureFormatR8Uint, // each texel holds a wgpu.ShadingRate
	Usage:  wgpu.TextureUsageShadingRate | wgpu.TextureUsageRenderAttachment,
	// one texel per tile, rounded up
})
pass, err := encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
	ColorAttachments: colors,
	ShadingRate:      ratesView,
})
```

## Rules

- Where both rates apply, the coarser one counts on each axis.
- `ShadingRateFixed` added to the rate of a draw makes the texture not count for it. Use it for shaders that discard: they would cut out whole blocks.
- A pipeline for passes with the texture needs `RenderPipelineDescriptor.ShadingRate`, and cannot be used in passes without it.
- The texture has one mip level, layer and sample, and covers the whole pass. A shader fills it as a render target.
- The device uses a finer rate where it has to: when the shader writes depth or runs once per sample, and for block sizes it does not support with the sample count.

## Backends

Only Vulkan offers the feature. It needs `VK_KHR_fragment_shading_rate` with rates for the draw and for the attachment, and `VK_KHR_load_store_op_none`. On a device opened with the feature all pipelines set the rate, which costs one more command per render pass.
