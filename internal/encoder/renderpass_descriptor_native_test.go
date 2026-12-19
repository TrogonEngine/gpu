//go:build !rust && !(js && wasm)

package encoder

import (
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/resource"
)

// namedHALTexture is a HAL texture with an identity, so a test can tell
// which texture a lookup returned.
type namedHALTexture struct {
	hal.Texture
	name string
}

// TestConvertRenderPassDescResolvesAttachments checks the core descriptor
// built for a pass with more attachments than the conversion keeps inline:
// every attachment is converted in order, and ResolveAttachmentTexture maps
// each converted view to the HAL texture of its own parent texture handle.
func TestConvertRenderPassDescResolvesAttachments(t *testing.T) {
	device, view := newTestCoreDevice(t)
	newTexture := func(name string) (*resource.TextureView, hal.Texture) {
		coreTex := core.NewTexture(
			testHALTexture{}, device,
			gputypes.TextureFormatRGBA8Unorm, gputypes.TextureDimension2D,
			gputypes.TextureUsageRenderAttachment,
			gputypes.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
			1, 1, name,
		)
		t.Cleanup(coreTex.Destroy)
		raw := namedHALTexture{name: name}
		texture := resource.NewTexture(raw, view, gputypes.TextureFormatRGBA8Unorm, nil, coreTex)
		return newTestTextureView(t, device, view, texture), raw
	}

	const colors = 3
	desc := &RenderPassDescriptor{Label: "many"}
	var want []hal.Texture
	for i := 0; i < colors; i++ {
		color, colorRaw := newTexture(fmt.Sprintf("color%d", i))
		target, targetRaw := newTexture(fmt.Sprintf("resolve%d", i))
		desc.ColorAttachments = append(desc.ColorAttachments, RenderPassColorAttachment{
			View: color, ResolveTarget: target, LoadOp: gputypes.LoadOpClear,
		})
		want = append(want, colorRaw, targetRaw)
	}
	depth, depthRaw := newTexture("depth")
	desc.DepthStencilAttachment = &RenderPassDepthStencilAttachment{View: depth, DepthReadOnly: true}
	want = append(want, depthRaw)

	coreDesc := convertRenderPassDesc(desc)
	if coreDesc.Label != "many" {
		t.Errorf("Label = %q, want %q", coreDesc.Label, "many")
	}
	if len(coreDesc.ColorAttachments) != colors {
		t.Fatalf("%d color attachments, want %d", len(coreDesc.ColorAttachments), colors)
	}
	got := make([]hal.Texture, 0, len(want))
	for i, ca := range coreDesc.ColorAttachments {
		if ca.LoadOp != gputypes.LoadOpClear {
			t.Errorf("color attachment %d: LoadOp = %v, want clear", i, ca.LoadOp)
		}
		got = append(got, coreDesc.ResolveAttachmentTexture(ca.View), coreDesc.ResolveAttachmentTexture(ca.ResolveTarget))
	}
	ds := coreDesc.DepthStencilAttachment
	if ds == nil || !ds.DepthReadOnly {
		t.Fatalf("depth/stencil attachment = %+v, want the read-only depth view", ds)
	}
	got = append(got, coreDesc.ResolveAttachmentTexture(ds.View))
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("attachment view %d resolves to %v, want %v", i, got[i], want[i])
		}
	}
	if tex := coreDesc.ResolveAttachmentTexture(&core.TextureView{}); tex != nil {
		t.Errorf("a view the conversion did not create resolves to %v, want nil", tex)
	}
}

// TestRenderPassConversionReuse checks a conversion an encoder reuses for a
// later pass: the second pass's views resolve to its own textures, each
// attachment has its own core view, and the view storage of the first pass
// is reused.
func TestRenderPassConversionReuse(t *testing.T) {
	device, view := newTestCoreDevice(t)
	newTexture := func(name string) (*resource.TextureView, hal.Texture) {
		coreTex := core.NewTexture(
			testHALTexture{}, device,
			gputypes.TextureFormatRGBA8Unorm, gputypes.TextureDimension2D,
			gputypes.TextureUsageRenderAttachment,
			gputypes.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
			1, 1, name,
		)
		t.Cleanup(coreTex.Destroy)
		raw := namedHALTexture{name: name}
		texture := resource.NewTexture(raw, view, gputypes.TextureFormatRGBA8Unorm, nil, coreTex)
		return newTestTextureView(t, device, view, texture), raw
	}

	c := &renderPassConversion{views: new([3]core.TextureView)}
	first, _ := newTexture("first")
	firstDesc := c.convertDesc(&RenderPassDescriptor{
		ColorAttachments: []RenderPassColorAttachment{{View: first, LoadOp: gputypes.LoadOpClear}},
	})
	firstView := firstDesc.ColorAttachments[0].View

	color, colorRaw := newTexture("color")
	depth, depthRaw := newTexture("depth")
	desc := c.convertDesc(&RenderPassDescriptor{
		Label:                  "second",
		ColorAttachments:       []RenderPassColorAttachment{{View: color, LoadOp: gputypes.LoadOpLoad}},
		DepthStencilAttachment: &RenderPassDepthStencilAttachment{View: depth},
	})
	if desc.Label != "second" || len(desc.ColorAttachments) != 1 {
		t.Fatalf("second pass descriptor = %+v", desc)
	}
	if got := desc.ResolveAttachmentTexture(desc.ColorAttachments[0].View); got != colorRaw {
		t.Errorf("color view resolves to %v, want %v", got, colorRaw)
	}
	if got := desc.ResolveAttachmentTexture(desc.DepthStencilAttachment.View); got != depthRaw {
		t.Errorf("depth view resolves to %v, want %v", got, depthRaw)
	}
	if desc.ColorAttachments[0].View.Parent == nil || desc.DepthStencilAttachment.View.Parent == nil {
		t.Error("reused views lost their parent textures")
	}
	if desc.ColorAttachments[0].View == desc.DepthStencilAttachment.View {
		t.Error("two attachments share one core view")
	}
	// The first pass's view slot now holds the second pass's color view.
	if firstView != desc.ColorAttachments[0].View {
		t.Errorf("reused conversion did not reuse its view storage")
	}
}

func BenchmarkConvertPassColors(b *testing.B) {
	for _, n := range []int{1, 2, 4, 8} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			var c renderPassConversion
			desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, n)}
			for b.Loop() {
				c.convertDesc(&desc)
			}
		})
	}
}

func BenchmarkConvertRepeatedPassViews(b *testing.B) {
	for _, n := range []int{1, 2, 4, 8} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			c := renderPassConversion{views: new([3]core.TextureView)}
			desc := RenderPassDescriptor{ColorAttachments: make([]RenderPassColorAttachment, n)}
			for i := range desc.ColorAttachments {
				desc.ColorAttachments[i].View = new(resource.TextureView)
			}
			b.ReportAllocs()
			for b.Loop() {
				c.convertDesc(&desc)
			}
		})
	}
}

func TestConvertRepeatedPassOverflow(t *testing.T) {
	device, view := newTestCoreDevice(t)
	c := &renderPassConversion{views: new([3]core.TextureView)}
	colors := make([]RenderPassColorAttachment, 0, 8)
	for i := range 8 {
		raw := namedHALTexture{name: fmt.Sprint(i)}
		texture := resource.NewTexture(raw, view, gputypes.TextureFormatRGBA8Unorm, nil, nil)
		colors = append(colors, RenderPassColorAttachment{View: newTestTextureView(t, device, view, texture)})
	}
	for _, n := range []int{1, 8, 4, 8, 1, 0} {
		desc := c.convertDesc(&RenderPassDescriptor{ColorAttachments: colors[:n]})
		if len(desc.ColorAttachments) != n || len(c.textures) != n {
			t.Fatalf("want %d colors, got %d colors and %d textures", n, len(desc.ColorAttachments), len(c.textures))
		}
		for i, ca := range desc.ColorAttachments {
			if desc.ResolveAttachmentTexture(ca.View) != (namedHALTexture{name: fmt.Sprint(i)}) {
				t.Fatalf("pass with %d colors resolved wrong texture at %d", n, i)
			}
		}
	}
	for _, entry := range c.texturesBuf {
		if entry.view != nil || entry.texture != nil {
			t.Fatal("stale inline texture reference")
		}
	}
	for _, entry := range c.textures[:cap(c.textures)] {
		if entry.view != nil || entry.texture != nil {
			t.Fatal("stale overflow texture reference")
		}
	}
}
