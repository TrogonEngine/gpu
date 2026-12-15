//go:build !(js && wasm)

package software

import (
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// BenchmarkTextureCopyRoundTrip measures the linear copies between a
// texture and memory (copyLinear): each iteration uploads every mip level of
// an RGBA8 texture with Queue.WriteTexture and reads them all back into a
// buffer with one CopyTextureToBuffer per level. "padded" lays the rows out
// 256-byte aligned with a gap, so they are not contiguous in memory.
func BenchmarkTextureCopyRoundTrip(b *testing.B) {
	for _, bc := range []struct {
		size, mips uint32
		padded     bool
	}{
		{64, 1, false},
		{128, 8, false},
		{512, 1, false},
		{200, 1, true},
	} {
		name := fmt.Sprintf("%dx%d", bc.size, bc.size)
		if bc.mips > 1 {
			name += fmt.Sprintf("-mips%d", bc.mips)
		}
		if bc.padded {
			name += "-padded"
		}
		b.Run(name, func(b *testing.B) {
			backend := NewBackend()
			instance, _ := backend.CreateInstance(&hal.InstanceDescriptor{})
			defer instance.Destroy()
			adapters := instance.EnumerateAdapters(nil)
			openDev, _ := adapters[0].Adapter.Open(0, gputypes.DefaultLimits())
			defer openDev.Device.Destroy()
			dev, queue := openDev.Device.(*Device), openDev.Queue

			tex, err := dev.CreateTexture(&hal.TextureDescriptor{
				Size:          hal.Extent3D{Width: bc.size, Height: bc.size, DepthOrArrayLayers: 1},
				Format:        gputypes.TextureFormatRGBA8Unorm,
				MipLevelCount: bc.mips,
				Usage:         gputypes.TextureUsageCopySrc | gputypes.TextureUsageCopyDst,
			})
			if err != nil {
				b.Fatalf("CreateTexture: %v", err)
			}
			type level struct {
				size   hal.Extent3D
				layout hal.ImageDataLayout
				data   []byte
			}
			levels := make([]level, 0, bc.mips)
			var total uint64
			for l := range bc.mips {
				w := max(bc.size>>l, 1)
				bpr := w * 4
				if bc.padded {
					bpr = (bpr+255)/256*256 + 256
				}
				lv := level{
					size:   hal.Extent3D{Width: w, Height: w, DepthOrArrayLayers: 1},
					layout: hal.ImageDataLayout{Offset: total, BytesPerRow: bpr, RowsPerImage: w},
				}
				lv.data = make([]byte, uint64(bpr)*uint64(w))
				for i := range lv.data {
					lv.data[i] = byte(i * 31)
				}
				total += uint64(len(lv.data))
				levels = append(levels, lv)
			}
			out, err := dev.CreateBuffer(&hal.BufferDescriptor{Size: total, Usage: gputypes.BufferUsageCopyDst | gputypes.BufferUsageMapRead})
			if err != nil {
				b.Fatalf("CreateBuffer: %v", err)
			}

			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				for l, lv := range levels {
					dst := &hal.ImageCopyTexture{Texture: tex, MipLevel: uint32(l)}
					layout := lv.layout
					layout.Offset = 0
					if err := queue.WriteTexture(dst, lv.data, &layout, &lv.size); err != nil {
						b.Fatalf("WriteTexture: %v", err)
					}
				}
				enc, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
				if err != nil {
					b.Fatalf("CreateCommandEncoder: %v", err)
				}
				regions := make([]hal.BufferTextureCopy, len(levels))
				for l, lv := range levels {
					regions[l] = hal.BufferTextureCopy{
						BufferLayout: lv.layout,
						TextureBase:  hal.ImageCopyTexture{Texture: tex, MipLevel: uint32(l)},
						Size:         lv.size,
					}
				}
				enc.CopyTextureToBuffer(tex, out, regions)
				submit(b, enc)
			}
		})
	}
}
