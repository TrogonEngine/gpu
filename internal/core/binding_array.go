//go:build !(js && wasm)

package core

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/nativefeature"
)

// ValidateBindingArrayLayout checks the binding arrays of a layout. maxTextures is
// what the device takes in all arrays together. It is a limit of its own, as
// in Rust wgpu (max_binding_array_elements_per_shader_stage): the WebGPU limit
// on sampled textures is 16 by default, and raising it for the arrays would
// raise it for every other layout too.
//
// Only sampled textures can be arrays: they are what a material table needs,
// and descriptor indexing support for the other types is far less common.
func ValidateBindingArrayLayout(desc *hal.BindGroupLayoutDescriptor, features gputypes.Features, maxTextures uint32) error {
	if len(desc.Arrays) == 0 {
		return nil
	}
	if err := RequireFeature(features, nativefeature.BindlessTextures, "CreateBindGroupLayout"); err != nil {
		return err
	}
	entries := newLayoutEntryFinder(desc.Entries)
	seen := make(map[uint32]bool, len(desc.Arrays))
	var total uint64
	for _, a := range desc.Arrays {
		entry := entries.find(a.Binding)
		switch {
		case entry == nil:
			return fmt.Errorf("bind group layout %q: array binding %d has no entry", desc.Label, a.Binding)
		case entry.Texture == nil:
			return fmt.Errorf("bind group layout %q: array binding %d is not a sampled texture", desc.Label, a.Binding)
		case seen[a.Binding]:
			return fmt.Errorf("bind group layout %q: binding %d is made an array twice", desc.Label, a.Binding)
		case a.Count == 0:
			return fmt.Errorf("bind group layout %q: array binding %d has no room", desc.Label, a.Binding)
		}
		seen[a.Binding] = true
		total += uint64(a.Count)
	}
	if total > uint64(maxTextures) {
		return fmt.Errorf("bind group layout %q: %d textures in arrays exceeds limit %d", desc.Label, total, maxTextures)
	}
	return nil
}

// CheckBindingArrayTotal holds the arrays of all groups of a pipeline layout to
// maxTextures: a shader sees them together, and the limit counts what it sees.
func CheckBindingArrayTotal(label string, total uint64, maxTextures uint32) error {
	if total > uint64(maxTextures) {
		return fmt.Errorf("pipeline layout %q: %d textures in the arrays of its groups exceeds limit %d", label, total, maxTextures)
	}
	return nil
}

// BindingArrayViews is what validation reads from the views of one array of a
// bind group: its binding and the format, dimension, usage and sample count of
// each view.
type BindingArrayViews struct {
	Binding uint32
	Views   []BindingArrayView
}

// BindingArrayView describes one element of a texture array.
type BindingArrayView struct {
	Format      gputypes.TextureFormat
	Dimension   gputypes.TextureViewDimension
	Usage       gputypes.TextureUsage
	SampleCount uint32
}

// ValidateBindingArrays checks the arrays of a bind group against the arrays
// of its layout: every array is filled once, with views its entry accepts.
func ValidateBindingArrays(label string, layout []gputypes.BindGroupLayoutEntry, declared []hal.BindingArray, arrays []BindingArrayViews, features gputypes.Features) error {
	if len(arrays) != len(declared) {
		return fmt.Errorf("bind group %q: %d texture arrays, layout has %d", label, len(arrays), len(declared))
	}
	entries := newLayoutEntryFinder(layout)
	seen := make(map[uint32]bool, len(arrays))
	for _, a := range arrays {
		var room uint32
		for _, d := range declared {
			if d.Binding == a.Binding {
				room = d.Count
			}
		}
		if room == 0 {
			return fmt.Errorf("bind group %q: binding %d is not an array in the layout", label, a.Binding)
		}
		if seen[a.Binding] {
			return fmt.Errorf("bind group %q: texture array %d is given twice", label, a.Binding)
		}
		seen[a.Binding] = true
		if len(a.Views) == 0 || len(a.Views) > int(room) {
			return fmt.Errorf("bind group %q: texture array %d has %d views, want 1 to %d", label, a.Binding, len(a.Views), room)
		}
		want := entries.find(a.Binding).Texture
		for i, v := range a.Views {
			if err := checkArrayView(want, v, features); err != nil {
				return fmt.Errorf("bind group %q: texture array %d, element %d: %w", label, a.Binding, i, err)
			}
		}
	}
	return nil
}

func checkArrayView(want *gputypes.TextureBindingLayout, v BindingArrayView, features gputypes.Features) error {
	dimension := want.ViewDimension
	if dimension == gputypes.TextureViewDimensionUndefined {
		dimension = gputypes.TextureViewDimension2D
	}
	switch {
	case v.Usage&gputypes.TextureUsageTextureBinding == 0:
		return fmt.Errorf("the texture was created without TextureUsageTextureBinding")
	case v.Dimension != dimension:
		return fmt.Errorf("view dimension %v, layout wants %v", v.Dimension, dimension)
	case (v.SampleCount > 1) != want.Multisampled:
		return fmt.Errorf("sample count %d, layout has multisampled = %t", v.SampleCount, want.Multisampled)
	case want.SampleType == gputypes.TextureSampleTypeFloat && isUnfilterable32BitFloatFormat(v.Format):
		return RequireFeature(features, gputypes.FeatureFloat32Filterable, "CreateBindGroup")
	}
	return nil
}

// Convert returns convert of every element, and nil for nil. It unwraps lists
// of public handles.
func Convert[From, To any](in []From, convert func(From) To) []To {
	if in == nil {
		return nil
	}
	out := make([]To, len(in))
	for i, v := range in {
		out[i] = convert(v)
	}
	return out
}

// HasBindingArrays reports whether the device was opened with texture arrays.
func (d *Device) HasBindingArrays() bool {
	return d.Features.Contains(nativefeature.BindlessTextures)
}
