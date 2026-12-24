package wgpu

// BindingArray gives the texture entry at Binding room for Count textures. The
// shader declares it as
//
//	enable wgpu_binding_array;
//	@group(0) @binding(1) var maps: binding_array<texture_2d<f32>, 256>;
//
// with a size of at most Count, and may index it with any value: an index past
// the end reads the last texture.
type BindingArray struct {
	Binding uint32
	Count   uint32
}

// TextureArray fills the array at Binding with at least one and at most
// BindingArray.Count views. The slots after the last view repeat the first
// one, so a shader can never reach an empty slot. A bind group does not
// change: to add a texture, create another group.
type TextureArray struct {
	Binding uint32
	Views   []*TextureView
}
