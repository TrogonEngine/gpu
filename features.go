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
	// FeatureAsyncCompute gives the device a second queue for compute work,
	// which the hardware can run beside the drawing of the first. See
	// Device.AsyncQueue.
	FeatureAsyncCompute = nativefeature.AsyncCompute
	// FeatureVariableRateShading runs the fragment shader once for a block of
	// pixels instead of once for each. See ShadingRate.
	FeatureVariableRateShading = nativefeature.VariableRateShading
	// FeatureMeshShader lets a render pipeline build its meshes in a compute
	// like shader instead of reading vertices. See MeshState.
	FeatureMeshShader = nativefeature.MeshShader
	// FeatureLowLatency lets the driver say when a surface begins its frames,
	// so that they do not wait in the queue of the GPU. See LatencyMode.
	FeatureLowLatency = nativefeature.LowLatency
)
