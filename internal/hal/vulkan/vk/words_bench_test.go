//go:build !(js && wasm)

// SPDX-License-Identifier: MIT

package vk

import "testing"

// BenchmarkCommandBufferCycle measures three individual driver entries.
// The pool is idle before timing. Each empty recording is reset without
// submission so measured time excludes queue waits.
func BenchmarkCommandBufferCycle(b *testing.B) {
	f := newDrawFixture(b)
	f.finish(b)
	info := CommandBufferBeginInfo{SType: StructureTypeCommandBufferBeginInfo}
	b.ReportAllocs()
	for b.Loop() {
		if r := f.c.ResetCommandPool(f.device, f.cmdPool, 0); r != Success {
			b.Fatal(r)
		}
		if r := f.c.BeginCommandBuffer(f.cmd, &info); r != Success {
			b.Fatal(r)
		}
		if r := f.c.EndCommandBuffer(f.cmd); r != Success {
			b.Fatal(r)
		}
	}
}
