//go:build !(js && wasm)

package device

import (
	"testing"

	"github.com/gogpu/gputypes"
)

func TestRayLayoutLimits(t *testing.T) {
	limits := gputypes.DefaultLimits().UsingMinimumSupportedAccelerationStructureValues()
	limits.MaxBuffersAndAccelerationStructuresPerShaderStage = 2
	feature := gputypes.Features(gputypes.FeatureRayQuery)
	scene := gputypes.BindGroupLayoutEntry{Visibility: gputypes.ShaderStageCompute, AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}}
	buf := gputypes.BindGroupLayoutEntry{Visibility: gputypes.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeReadOnlyStorage}}
	other := scene
	other.Visibility = gputypes.ShaderStageFragment
	conflict := scene
	conflict.Buffer = buf.Buffer
	ret := scene
	ret.AccelerationStructure = &gputypes.AccelerationStructureBindingLayout{VertexReturn: true}
	for _, tc := range []struct {
		name     string
		features gputypes.Features
		groups   []gputypes.BindGroupLayoutEntry
		valid    bool
	}{
		{"no feature", 0, []gputypes.BindGroupLayoutEntry{scene}, false},
		{"conflict", feature, []gputypes.BindGroupLayoutEntry{conflict}, false},
		{"vertex return", feature, []gputypes.BindGroupLayoutEntry{ret}, false},
		{"stage visibility", feature, []gputypes.BindGroupLayoutEntry{scene, other, buf}, true},
		{"too many scenes", feature, []gputypes.BindGroupLayoutEntry{scene, scene}, false},
		{"too many combined", feature, []gputypes.BindGroupLayoutEntry{buf, buf, scene}, false},
		{"reverse order", feature, []gputypes.BindGroupLayoutEntry{scene, buf, buf}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var r rayBindings
			var err error
			for _, e := range tc.groups {
				if err = r.add([]gputypes.BindGroupLayoutEntry{e}, tc.features, limits); err != nil {
					break
				}
			}
			if (err == nil) != tc.valid {
				t.Fatalf("valid=%v, error=%v", tc.valid, err)
			}
		})
	}
}
