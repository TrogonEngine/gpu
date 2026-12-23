//go:build !(js && wasm)

package vulkan

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

func TestHDR10RequiresPQPair(t *testing.T) {
	const packed = vk.FormatA2b10g10r10UnormPack32
	s := swapchainSurfaceSnapshot{formats: []vk.SurfaceFormatKHR{{Format: packed, ColorSpace: vk.ColorSpaceSrgbNonlinearKhr}, {Format: packed, ColorSpace: vk.ColorSpaceHdr10HlgExt}}}
	if _, e := s.formatFor(gputypes.TextureFormatRGB10A2Unorm); e == nil {
		t.Fatal("accepted non-PQ surface")
	}
	pq := vk.SurfaceFormatKHR{Format: packed, ColorSpace: vk.ColorSpaceHdr10St2084Ext}
	s.formats = append(s.formats, pq)
	if f, e := s.formatFor(gputypes.TextureFormatRGB10A2Unorm); e != nil || f != pq {
		t.Fatal(f, e)
	}
}
