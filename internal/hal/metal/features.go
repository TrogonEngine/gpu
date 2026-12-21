// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package metal

import "github.com/gogpu/gputypes"

// adapterFeatures returns the features a Metal adapter offers, given the
// block-compressed texture families its device samples
// ([deviceCompression]).
//
// TimestampQuery is left out although Rust wgpu-hal offers it on GPUs with
// counter sampling (metal/adapter.rs): CreateQuerySet has no
// MTLCounterSampleBuffer implementation yet and returns
// hal.ErrTimestampsNotSupported (FEAT-QUERY-METAL-001).
func adapterFeatures(etc2, astc, bc bool) gputypes.Features {
	var features gputypes.Features
	features.Insert(gputypes.FeatureDepthClipControl)
	// Each stage reserves a buffer slot for set*Bytes uploads.
	features.Insert(gputypes.FeaturePushConstants)
	if bc {
		features.Insert(gputypes.FeatureTextureCompressionBC)
	}
	if etc2 {
		features.Insert(gputypes.FeatureTextureCompressionETC2)
	}
	if astc {
		features.Insert(gputypes.FeatureTextureCompressionASTC)
	}
	return features
}
