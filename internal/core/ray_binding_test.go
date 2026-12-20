//go:build !(js && wasm)

package core

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

func TestSceneBindingValidation(t *testing.T) {
	scene := gputypes.BindGroupLayoutEntry{AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}}
	binding := gputypes.BindGroupEntry{Resource: gputypes.AccelerationStructureBinding{AccelerationStructure: 1}}
	feature := gputypes.Features(gputypes.FeatureRayQuery)
	for _, tc := range []struct {
		name     string
		layout   gputypes.BindGroupLayoutEntry
		entry    gputypes.BindGroupEntry
		features gputypes.Features
		valid    bool
	}{
		{"valid", scene, binding, feature, true},
		{"no feature", scene, binding, 0, false},
		{"missing", scene, gputypes.BindGroupEntry{}, feature, false},
		{"missing handle", scene, gputypes.BindGroupEntry{Resource: gputypes.AccelerationStructureBinding{}}, feature, false},
		{"other declaration", gputypes.BindGroupLayoutEntry{Buffer: &gputypes.BufferBindingLayout{}}, binding, feature, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			desc := &hal.BindGroupDescriptor{Layout: mockBindGroupLayout{}, Entries: []gputypes.BindGroupEntry{tc.entry}}
			err := ValidateBindGroupDescriptor(desc, []gputypes.BindGroupLayoutEntry{tc.layout}, nil, nil, nil, gputypes.Limits{}, tc.features)
			if (err == nil) != tc.valid {
				t.Fatalf("valid=%v err=%v", tc.valid, err)
			}
		})
	}
}
