// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package metal

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// TestAdapterFeaturesCompression: each texture compression feature follows
// its own probe, so an Intel Mac offers BC alone, an iPhone ETC2 and ASTC,
// and an Apple silicon Mac all three.
func TestAdapterFeaturesCompression(t *testing.T) {
	for _, c := range []struct {
		name           string
		etc2, astc, bc bool
	}{
		{"Intel Mac", false, false, true},
		{"iPhone", true, true, false},
		{"Apple silicon Mac", true, true, true},
		{"Apple1 only", true, false, false},
	} {
		f := adapterFeatures(c.etc2, c.astc, c.bc)
		if f.Contains(gputypes.FeatureTextureCompressionETC2) != c.etc2 ||
			f.Contains(gputypes.FeatureTextureCompressionASTC) != c.astc ||
			f.Contains(gputypes.FeatureTextureCompressionBC) != c.bc {
			t.Errorf("%s: features %v", c.name, f)
		}
		if !f.Contains(gputypes.FeatureDepthClipControl) || !f.Contains(gputypes.FeaturePushConstants) || f.Contains(gputypes.FeatureTimestampQuery) {
			t.Errorf("%s: features %v", c.name, f)
		}
	}
}
