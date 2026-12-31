//go:build !(js && wasm)

package vk

import (
	"testing"
	"unsafe"
)

func BenchmarkVertexBatch(b *testing.B) {
	var fn byte
	p := unsafe.Pointer(&fn)
	for _, paired := range []bool{false, true} {
		label := "single"
		if paired {
			label = "mesh_instance"
		}
		b.Run(label, func(b *testing.B) {
			l := NewCmdList(&Commands{cmdBindVertexBuffers: p, cmdBindIndexBuffer: p, cmdDrawIndexed: p})
			l.SetHold(true)
			record := func() int {
				for i := range 256 {
					l.BindVertexBuffer(1, 0, Buffer(i+1), 0)
					if paired {
						l.BindVertexBuffer(1, 1, 1000, DeviceSize(64*i))
					}
					l.BindIndexBuffer(1, Buffer(i+300), 0, 1)
					l.DrawIndexed(1, 6, 1, 0, 0, 0)
				}
				calls := l.prepareBatch()
				clear(calls)
				l.Discard()
				return len(calls)
			}
			n := record()
			b.ReportAllocs()
			for b.Loop() {
				record()
			}
			b.ReportMetric(float64(n), "calls/op")
		})
	}
}
