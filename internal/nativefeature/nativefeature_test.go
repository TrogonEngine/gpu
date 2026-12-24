// SPDX-License-Identifier: MIT

package nativefeature

import (
	"math/bits"
	"testing"

	"github.com/gogpu/gputypes"
)

func TestBitsAreFree(t *testing.T) {
	seen := 0
	for bit := range 64 {
		f := gputypes.Feature(1) << bit
		if !All.Contains(f) {
			continue
		}
		seen++
		if name := f.String(); name != gputypes.Feature(0).String() {
			t.Errorf("bit %d is also gputypes.%s", bit, name)
		}
		if Name(f) == f.String() {
			t.Errorf("bit %d has no name", bit)
		}
	}
	if seen != bits.OnesCount64(uint64(All)) || seen == 0 {
		t.Fatalf("saw %d features", seen)
	}
	if got := Name(gputypes.FeatureRayQuery); got != "RayQuery" {
		t.Errorf("Name(FeatureRayQuery) = %q", got)
	}
}
