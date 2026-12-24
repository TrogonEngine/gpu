package wgpu

import "github.com/trogonengine/gpu/internal/nativefeature"

// Features beyond WebGPU that gputypes has no name for. An adapter lists the
// ones it has in Adapter.Features; ask for them in DeviceDescriptor like any
// other feature. No browser has them.
const (
	// FeatureBindlessTextures lets a bind group layout declare an array of
	// sampled textures that a shader indexes with any value, also one that
	// differs between the pixels of a draw. See BindingArray.
	FeatureBindlessTextures = nativefeature.BindlessTextures
)
