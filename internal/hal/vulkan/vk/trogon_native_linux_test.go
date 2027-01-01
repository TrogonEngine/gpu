//go:build trogonnative && (amd64 || arm64) && !android

package vk

import (
	"runtime"
	"sync"
	"syscall"
	"testing"
	"unsafe"

	"runtime/native"
)

// Keep one callback slot even across repeated test runs.
var drawProbe = sync.OnceValue(func() uintptr {
	return native.NewCallback(func(h, a, b, c, d uintptr) uintptr {
		drawReceived = [5]uintptr{h, a, b, c, d}
		drawThread = syscall.Gettid()
		stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
		runtime.GC()
		return 0
	})
})

var drawReceived [5]uintptr
var drawThread int

var indexedProbe = sync.OnceValue(func() uintptr {
	return native.NewCallback(func(h uintptr, a, b, c uint32, offset int32, first uint32) uintptr {
		indexedReceived = [6]int64{int64(h), int64(a), int64(b), int64(c), int64(offset), int64(first)}
		drawThread = syscall.Gettid()
		stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
		runtime.GC()
		return 0
	})
})

var indexedReceived [6]int64

func TestTrogonNativeDrawIndexed(t *testing.T) {
	if runtime.TrogonCallHandle5(0, 0, 1, 2, 3, -4, 5) {
		t.Fatal("called a missing function")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	thread := syscall.Gettid()
	const handle = 0x1122334455667788
	for _, offset := range []int32{-1, -1 << 31, 0, 1<<31 - 1} {
		if !runtime.TrogonCallHandle5(indexedProbe(), handle, 0xffffffff, 2, 3, offset, 0x80000001) {
			t.Fatal("native runtime unavailable")
		}
		want := [6]int64{handle, 0xffffffff, 2, 3, int64(offset), 0x80000001}
		if indexedReceived != want || drawThread != thread || syscall.Gettid() != thread {
			t.Fatalf("received %v on thread %d, want %v on thread %d", indexedReceived, drawThread, want, thread)
		}
	}
}

func TestTrogonNativeDraw(t *testing.T) {
	if runtime.TrogonCallHandle4(0, 0, 1, 2, 3, 4) {
		t.Fatal("called a missing function")
	}
	// A native callback may move the goroutine stack before returning.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	thread := syscall.Gettid()
	fn := drawProbe()
	for i := uintptr(0); i < 4; i++ {
		h := 0x1122334455667700 + i
		if !runtime.TrogonCallHandle4(fn, h, 0x80000001, 2, 3, 0xffffffff) {
			t.Fatal("native runtime unavailable")
		}
		if want := [5]uintptr{h, 0x80000001, 2, 3, 0xffffffff}; drawReceived != want {
			t.Fatalf("received %#x, want %#x", drawReceived, want)
		}
		if drawThread != thread || syscall.Gettid() != thread {
			t.Fatal("callback or caller changed OS thread")
		}
	}
}

func (f *drawFixture) mappedBuffer(tb testing.TB, size DeviceSize, usage BufferUsageFlagBits) (Buffer, unsafe.Pointer) {
	tb.Helper()
	info := BufferCreateInfo{SType: StructureTypeBufferCreateInfo, Size: size, Usage: BufferUsageFlags(usage)}
	var buf Buffer
	if r := f.c.CreateBuffer(f.device, &info, nil, &buf); r != Success {
		tb.Fatalf("vkCreateBuffer: %d", r)
	}
	var req MemoryRequirements
	f.c.GetBufferMemoryRequirements(f.device, buf, &req)
	mem := allocateHostVisible(tb, f.c, f.pd, f.device, req, nil)
	tb.Cleanup(func() { f.c.DestroyBuffer(f.device, buf, nil) })
	if r := f.c.BindBufferMemory(f.device, buf, mem, 0); r != Success {
		tb.Fatalf("vkBindBufferMemory: %d", r)
	}
	var mapped unsafe.Pointer
	var pin runtime.Pinner
	pin.Pin(&mapped)
	defer pin.Unpin()
	if r := f.c.MapMemory(f.device, mem, 0, size, 0, uintptr(unsafe.Pointer(&mapped))); r != Success {
		tb.Fatalf("vkMapMemory: %d", r)
	}
	tb.Cleanup(func() { f.c.UnmapMemory(f.device, mem) })
	return buf, mapped
}

func (f *drawFixture) bindIndices(tb testing.TB) {
	tb.Helper()
	buf, data := f.mappedBuffer(tb, 16, BufferUsageIndexBufferBit)
	// firstIndex=1 and vertexOffset=-1 must produce vertex IDs 0, 1, 2.
	*(*[4]uint32)(data) = [4]uint32{1, 1, 2, 3}
	f.indices = buf
	f.c.CmdBindIndexBuffer(f.cmd, buf, 0, IndexTypeUint32)
}

func (f *drawFixture) copyColor(t *testing.T, dst Buffer) {
	t.Helper()
	f.c.CmdEndRenderPass(f.cmd)
	color := ImageAspectFlags(ImageAspectColorBit)
	barrier := ImageMemoryBarrier{
		SType:         StructureTypeImageMemoryBarrier,
		SrcAccessMask: AccessFlags(AccessColorAttachmentWriteBit), DstAccessMask: AccessFlags(AccessTransferReadBit),
		OldLayout: ImageLayoutColorAttachmentOptimal, NewLayout: ImageLayoutTransferSrcOptimal,
		SrcQueueFamilyIndex: QueueFamilyIgnored, DstQueueFamilyIndex: QueueFamilyIgnored,
		Image: f.image, SubresourceRange: ImageSubresourceRange{AspectMask: color, LevelCount: 1, LayerCount: 1},
	}
	transfer := PipelineStageFlags(PipelineStageTransferBit)
	f.c.CmdPipelineBarrier(f.cmd, PipelineStageFlags(PipelineStageColorAttachmentOutputBit), transfer, 0, 0, nil, 0, nil, 1, &barrier)
	region := BufferImageCopy{
		ImageSubresource: ImageSubresourceLayers{AspectMask: color, LayerCount: 1},
		ImageExtent:      Extent3D{Width: drawFixtureSize, Height: drawFixtureSize, Depth: 1},
	}
	f.c.CmdCopyImageToBuffer(f.cmd, f.image, ImageLayoutTransferSrcOptimal, dst, 1, &region)
	host := MemoryBarrier{SType: StructureTypeMemoryBarrier, SrcAccessMask: AccessFlags(AccessTransferWriteBit), DstAccessMask: AccessFlags(AccessHostReadBit)}
	f.c.CmdPipelineBarrier(f.cmd, transfer, PipelineStageFlags(PipelineStageHostBit), 0, 1, &host, 0, nil, 0, nil)
	f.submit(t)
}

func TestTrogonDrawDispatch(t *testing.T) {
	f := newDrawFixture(t)
	f.bindIndices(t)
	const size = drawFixtureSize * drawFixtureSize * 4
	buf, mapped := f.mappedBuffer(t, size, BufferUsageTransferDstBit)
	list := NewCmdList(f.c)
	var want [size]byte
	for i, path := range []string{"generic", "indexed-generic", "native", "indexed-native", "batch", "indexed-batch"} {
		if i > 0 {
			if r := f.c.ResetCommandPool(f.device, f.cmdPool, 0); r != Success {
				t.Fatalf("vkResetCommandPool: %d", r)
			}
			f.begin(t)
		}
		switch path {
		case "generic":
			f.c.CmdDraw(f.cmd, 3, 1, 0, 0)
		case "indexed-generic":
			f.c.CmdDrawIndexed(f.cmd, 3, 1, 1, -1, 7)
		default:
			hold := path == "batch" || path == "indexed-batch"
			list.SetHold(hold)
			if path == "indexed-native" || path == "indexed-batch" {
				list.DrawIndexed(f.cmd, 3, 1, 1, -1, 7)
			} else {
				list.Draw(f.cmd, 3, 1, 0, 0)
			}
			if list.Pending() != hold {
				t.Fatalf("%s: unexpected pending state", path)
			}
			list.Flush()
		}
		f.copyColor(t, buf)
		got := *(*[size]byte)(mapped)
		if i == 0 {
			want = got
			if want == [size]byte{} {
				t.Fatal("reference draw produced an empty target")
			}
		} else if got != want {
			t.Fatalf("%s pixels %x, want %x", path, got, want)
		}
	}
}

func BenchmarkTrogonNativeDraw(b *testing.B) {
	benchmarkNativeDraw(b, false)
}

func BenchmarkTrogonNativeDrawIndexed(b *testing.B) {
	benchmarkNativeDraw(b, true)
}

func benchmarkNativeDraw(b *testing.B, indexed bool) {
	// Both paths use the same command buffer, device and procedure address.
	f := newDrawFixture(b)
	if f.c.cmdDraw == nil || f.c.cmdDrawIndexed == nil {
		b.Fatal("draw procedure unavailable")
	}
	if indexed {
		f.bindIndices(b)
	}
	for _, direct := range []bool{false, true} {
		name := "generic"
		if direct {
			name = "native"
		}
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			n := 0
			for b.Loop() {
				if indexed && direct {
					if !f.c.tryNativeDrawIndexed(f.cmd, 3, 1, 1, -1, 7) {
						b.Fatal("native runtime unavailable")
					}
				} else if indexed {
					f.c.CmdDrawIndexed(f.cmd, 3, 1, 1, -1, 7)
				} else if direct {
					if !f.c.tryNativeDraw(f.cmd, 3, 1, 0, 0) {
						b.Fatal("native runtime unavailable")
					}
				} else {
					f.c.CmdDraw(f.cmd, 3, 1, 0, 0)
				}
				n++
				if n == benchRecordLimit {
					b.StopTimer()
					f.restart(b)
					n = 0
					b.StartTimer()
				}
			}
			f.restart(b)
		})
	}
	f.finish(b)
}
