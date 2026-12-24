//go:build !(js && wasm)

package device

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/core/track"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/nativefeature"
	"github.com/trogonengine/gpu/internal/resource"
	"github.com/trogonengine/shader/ir"
)

// MaxBindingArrayTextures returns how many textures the arrays of one layout
// may hold together, 0 on a device without FeatureBindlessTextures.
func (d *Device) MaxBindingArrayTextures() uint32 {
	d = orZero(d)
	if d.core == nil || !d.core.Features.Contains(nativefeature.BindlessTextures) {
		return 0
	}
	if limited, ok := d.halDevice().(hal.BindingArrayDevice); ok {
		return limited.MaxBindingArrayTextures()
	}
	return 0
}

// halTextureArrays checks the texture arrays of a bind group and resolves
// their views. It returns nil for a group without arrays, which is every group
// of a program that does not use them.
func (d *Device) halTextureArrays(desc *BindGroupDescriptor) ([]hal.TextureArray, error) {
	if len(desc.Arrays) == 0 && len(desc.Layout.Arrays()) == 0 {
		return nil, nil
	}
	infos := make([]core.BindingArrayViews, len(desc.Arrays))
	out := make([]hal.TextureArray, len(desc.Arrays))
	for i, a := range desc.Arrays {
		infos[i] = core.BindingArrayViews{Binding: a.Binding, Views: make([]core.BindingArrayView, len(a.Views))}
		out[i] = hal.TextureArray{Binding: a.Binding, Views: make([]uintptr, len(a.Views))}
		for j, v := range a.Views {
			if v == nil {
				return nil, fmt.Errorf("wgpu: texture array %d, element %d: %w", a.Binding, j, core.ErrReleased)
			}
			view, parent := v.ResolveHAL(), v.Parent()
			if view == nil || parent == nil || parent.CoreTexture() == nil {
				return nil, fmt.Errorf("wgpu: texture array %d, element %d: %w", a.Binding, j, core.ErrReleased)
			}
			t := parent.CoreTexture()
			infos[i].Views[j] = core.BindingArrayView{
				Format: v.ViewFormat(), Dimension: v.Dimension(), Usage: t.Usage(), SampleCount: t.SampleCount(),
			}
			out[i].Views[j] = view.NativeHandle()
		}
	}
	return out, core.ValidateBindingArrays(desc.Label, desc.Layout.Entries(), desc.Layout.Arrays(), infos, d.core.Features)
}

// arrayViews returns every different view in the arrays as a plain entry, so
// that the code that keeps resources alive and tracks their use needs no
// second path. A material table repeats a few default textures thousands of
// times; tracking each view once keeps binding the table cheap.
func arrayViews(arrays []TextureArray) []BindGroupEntry {
	if len(arrays) == 0 {
		return nil
	}
	var out []BindGroupEntry
	seen := make(map[*resource.TextureView]bool)
	for _, a := range arrays {
		for _, v := range a.Views {
			if !seen[v] {
				seen[v] = true
				out = append(out, BindGroupEntry{Binding: a.Binding, TextureView: v})
			}
		}
	}
	return out
}

// addArrayUsages records that the group samples every texture of its arrays.
func addArrayUsages(usages *core.BindGroupUsages, views []BindGroupEntry) {
	for _, e := range views {
		view, texture := e.TextureView, e.TextureView.Parent()
		usages.Textures = append(usages.Textures, core.BindGroupTextureUse{
			Texture: texture.CoreTexture(),
			Subresources: texture.CoreTexture().Subresources(view.BaseMipLevel(), view.MipLevelCount(),
				view.BaseArrayLayer(), view.ArrayLayerCount()),
			Usage:   track.TextureUsesResource,
			Resolve: texture.ResolveHAL,
		})
	}
}

// checkBindingArray checks a binding array a shader uses against the layout.
// One longer than the layout's would read the descriptors of another binding,
// which no driver check stops.
func checkBindingArray(g *ir.GlobalVariable, inner ir.TypeInner, groups []*resource.BindGroupLayout) error {
	var room uint32
	if uint64(g.Binding.Group) < uint64(len(groups)) {
		for _, a := range groups[g.Binding.Group].Arrays() {
			if a.Binding == g.Binding.Binding {
				room = a.Count
			}
		}
	}
	array, isArray := inner.(ir.BindingArrayType)
	at := fmt.Sprintf("%q at @group(%d) @binding(%d)", g.Name, g.Binding.Group, g.Binding.Binding)
	switch {
	case isArray != (room > 0):
		return fmt.Errorf("wgpu: %s: binding array in the shader is %t, in the layout %t", at, isArray, room > 0)
	case !isArray:
		return nil
	case array.Size == nil:
		return fmt.Errorf("wgpu: %s needs a size: an index into an array without one cannot be checked", at)
	case *array.Size > room:
		return fmt.Errorf("wgpu: %s holds %d textures, the layout has room for %d", at, *array.Size, room)
	}
	return nil
}

// snapshotArrays copies the arrays of a layout descriptor.
func snapshotArrays(arrays []hal.BindingArray) []hal.BindingArray {
	return append([]hal.BindingArray(nil), arrays...)
}

// scalarEntries returns the layout entries that hold one resource.
func scalarEntries(l *resource.BindGroupLayout) []gputypes.BindGroupLayoutEntry {
	if len(l.Arrays()) == 0 {
		return l.Entries()
	}
	out := make([]gputypes.BindGroupLayoutEntry, 0, len(l.Entries()))
next:
	for _, e := range l.Entries() {
		for _, a := range l.Arrays() {
			if a.Binding == e.Binding {
				continue next
			}
		}
		out = append(out, e)
	}
	return out
}
