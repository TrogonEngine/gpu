//go:build trogonnative && !trogongenericdraw && (amd64 || arm64) && !android

package vk

import "runtime"

// Only immediate draws use these adapters. Held passes still cross
// into the driver once per batch, and the device owns the entry point.
func (c *Commands) tryNativeDraw(cb CommandBuffer, vertices, instances, firstVertex, firstInstance uint32) bool {
	return runtime.TrogonCallHandle4(uintptr(c.cmdDraw), uintptr(cb), vertices, instances, firstVertex, firstInstance)
}

func (c *Commands) tryNativeDrawIndexed(cb CommandBuffer, indices, instances, firstIndex uint32, vertexOffset int32, firstInstance uint32) bool {
	return runtime.TrogonCallHandle5(uintptr(c.cmdDrawIndexed), uintptr(cb), indices, instances, firstIndex, vertexOffset, firstInstance)
}
