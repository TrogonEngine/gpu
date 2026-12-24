# Texture arrays

With `FeatureBindlessTextures` one bind group can hold thousands of textures, and a shader picks one with an index. A renderer can then draw objects with different materials in one call.

```go
layout, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{
	Entries: entries, // binding 1 is a texture_2d<f32>
	Arrays:  []wgpu.BindingArray{{Binding: 1, Count: 4096}},
})
group, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{
	Layout:        layout,
	Entries:       others, // every binding but 1
	TextureArrays: []wgpu.TextureArray{{Binding: 1, Views: views}},
})
```

```wgsl
enable wgpu_binding_array;
@group(0) @binding(1) var maps: binding_array<texture_2d<f32>, 4096>;
```

## Rules

- The array in WGSL needs a size, at most the `Count` of the layout. The shader clamps every index to that size.
- A group takes from one view to `Count` views. The slots left over repeat the first view, so no slot is ever empty.
- A group does not change. To add a texture, make another group. One group with 4096 textures takes about 1.5 ms to make on an RTX 3070 Ti, so keep it between frames.
- `Device.MaxBindingArrayTextures` is the limit for all arrays of a pipeline layout, over all its groups. It does not count toward `MaxSampledTexturesPerShaderStage`.
- Only sampled textures can be arrays. Samplers and buffers cannot.

## Backends

Only Vulkan offers the feature. It needs `shaderSampledImageArrayNonUniformIndexing`, from Vulkan 1.2. The other backends do not list it in `Adapter.Features`, and `CreateBindGroupLayout` returns an error for `Arrays` without it.
