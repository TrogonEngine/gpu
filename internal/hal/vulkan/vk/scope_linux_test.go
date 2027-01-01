//go:build trogonnative && !android && (amd64 || arm64)

package vk

import (
	"os"
	"runtime"
	"runtime/native"
	"testing"
	"unsafe"
)

func fixtureScope(tb testing.TB, symbol string) native.Scope {
	tb.Helper()
	path := os.Getenv("TROGON_MODES_LIBRARY")
	if path == "" {
		tb.Skip("run trogon/verify-modes with a Vulkan loader")
	}
	lib, err := native.Open(path)
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() {
		if err := lib.Close(); err != nil {
			tb.Error(err)
		}
	})
	entry, err := lib.BindScope(symbol)
	if err != nil {
		tb.Fatal(err)
	}
	return entry
}

func TestTrogonScopeIndirect(t *testing.T) {
	const cb CommandBuffer = 0x1234567887654321
	const buffer Buffer = 0x1122334455667788
	const offset DeviceSize = 1 << 36
	for _, indexed := range []bool{false, true} {
		stride := uint32(16)
		if indexed {
			stride = 20
		}
		var got [][5]uintptr
		fn := native.NewCallback(func(h, buf, off, count, step uintptr) uintptr {
			got = append(got, [5]uintptr{h, buf, off, count, step})
			if len(got) == 1 {
				stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
				runtime.GC()
			}
			return 0
		})
		pc := *(*unsafe.Pointer)(unsafe.Pointer(&fn))
		c := new(Commands)
		if indexed {
			c.cmdDrawIndexedIndirect = pc
		} else {
			c.cmdDrawIndirect = pc
		}
		list := NewCmdList(c)
		run := func() bool { return list.TryIndirectScope(indexed, cb, buffer, offset, 3, stride) }
		list.SetHold(true)
		if run() {
			t.Fatal("ran held pass")
		}
		list.Draw(cb, 3, 1, 0, 0)
		list.SetHold(false)
		if run() {
			t.Fatal("overtook pending record")
		}
		list.Discard()
		if list.TryIndirectScope(indexed, cb, buffer, ^DeviceSize(0), 2, stride) ||
			list.TryIndirectScope(indexed, cb, buffer, offset, 0, stride) ||
			list.TryIndirectScope(!indexed, cb, buffer, offset, 3, stride) || len(got) != 0 {
			t.Fatal("accepted invalid span")
		}
		if !run() || len(got) != 3 || list.Pending() {
			t.Fatalf("scope failed: %v", got)
		}
		for i, v := range got {
			want := [5]uintptr{uintptr(cb), uintptr(buffer), uintptr(offset) + uintptr(i)*uintptr(stride), 1, uintptr(stride)}
			if v != want {
				t.Fatalf("record %d: %x want %x", i, v, want)
			}
		}
	}
}

func TestTrogonScopePixels(t *testing.T) {
	entry := fixtureScope(t, "render")
	f := newDrawFixture(t)
	f.bindIndices(t)
	const size = drawFixtureSize * drawFixtureSize * 4
	buf, mapped := f.mappedBuffer(t, size, BufferUsageTransferDstBit)
	list := NewCmdList(f.c)
	list.SetHold(true)
	if _, ok := list.RunDrawScope(f.cmd, entry, 0, 1, 0, false); ok {
		t.Fatal("held scope")
	}
	list.SetHold(false)
	var want [size]byte
	for i := range 4 {
		if i == 0 {
			f.c.CmdDraw(f.cmd, 3, 1, 0, 0)
		} else {
			if f.c.ResetCommandPool(f.device, f.cmdPool, 0) != Success {
				t.Fatal("reset")
			}
			f.begin(t)
			// A missing indexed binding is visible to the kernel. It must
			// report its own failure without causing automatic replay.
			if status, ok := list.RunDrawScope(f.cmd, entry, 0, 1, 1, false); !ok || status != -17 {
				t.Fatal(status, ok)
			}
			status, ok := list.RunDrawScope(f.cmd, entry, 0, 3, uintptr(i-1), i > 1)
			if !ok || status != 37 || list.Pending() {
				t.Fatalf("scope %d: %d %t", i, status, ok)
			}
		}
		f.copyColor(t, buf)
		got := *(*[size]byte)(mapped)
		if i == 0 {
			want = got
		}
		if got != want || got == [size]byte{} {
			t.Fatalf("scope %d pixels %x want %x", i, got, want)
		}
	}
}

func BenchmarkTrogonScope(b *testing.B) {
	entry := fixtureScope(b, "render")
	raw := fixtureScope(b, "baseline")
	for _, kind := range []struct {
		name    string
		indexed bool
	}{{"Draw", false}, {"DrawIndexed", true}} {
		b.Run(kind.name, func(b *testing.B) {
			f := newDrawFixture(b)
			target := f.c.cmdDraw
			var mode uintptr
			if kind.indexed {
				f.bindIndices(b)
				target = f.c.cmdDrawIndexed
				mode = 1
			}
			list := NewCmdList(f.c)
			for _, method := range []string{"raw", "go", "scope1", "scope64", "scope12000"} {
				b.Run(method, func(b *testing.B) {
					n := map[string]int{"go": 1, "scope1": 1, "scope64": 64, "scope12000": 12000}[method]
					if status, ok := list.RunDrawScope(f.cmd, entry, 0, 12000, mode, kind.indexed); !ok || status != 37 {
						b.Fatal(status, ok)
					}
					f.restart(b)
					b.ReportAllocs()
					b.ResetTimer()
					for done := 0; done < b.N; {
						limit := min(12000, b.N-done)
						if method == "raw" {
							status, err := raw.Run([6]uintptr{uintptr(target), uintptr(f.cmd), uintptr(limit), mode})
							if status != 0 || err != nil {
								b.Fatal(status, err)
							}
						} else if method == "go" {
							if kind.indexed {
								for range limit {
									list.DrawIndexed(f.cmd, 3, 1, 1, -1, 7)
								}
							} else {
								for range limit {
									list.Draw(f.cmd, 3, 1, 0, 0)
								}
							}
						} else {
							for j := 0; j < limit; j += n {
								status, ok := list.RunDrawScope(f.cmd, entry, 0, uintptr(min(n, limit-j)), mode, kind.indexed)
								if !ok || status != 37 {
									b.Fatal(status, ok)
								}
							}
						}
						b.StopTimer()
						f.restart(b)
						done += limit
						if done < b.N {
							b.StartTimer()
						}
					}
				})
			}
			f.finish(b)
		})
	}
}
