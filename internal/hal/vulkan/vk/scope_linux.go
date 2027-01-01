//go:build trogonnative && !android && (amd64 || arm64)

// SPDX-License-Identifier: MIT

package vk

import (
	"runtime/native"
	"unsafe"
)

// RunDrawScope lets a native routine drive an immediate render pass. The
// ABI words are context, command buffer, vkCmdDraw, vkCmdDrawIndexed and
// two application words. All state changes take effect as they are issued.
// Refuse an unreleased pass: its barriers must precede its draws.
// The caller owns resource validation and must not reenter this encoder.
func (l *CmdList) RunDrawScope(cb CommandBuffer, entry native.Scope, context, a, b uintptr, indexed bool) (int32, bool) {
	if l == nil || l.cmds == nil || cb == 0 || l.hold || l.Pending() || l.cmds.cmdDraw == nil || indexed && l.cmds.cmdDrawIndexed == nil {
		return 0, false
	}
	var indexedPC uintptr
	if indexed {
		indexedPC = uintptr(l.cmds.cmdDrawIndexed)
	}
	result, err := entry.Run([6]uintptr{context, uintptr(cb), uintptr(l.cmds.cmdDraw), indexedPC, a, b})
	return result, err == nil
}

var indirectScopePC unsafe.Pointer

// TryIndirectScope is the scalar fallback for a device that cannot record
// the requested indirect span as a single multi-draw. Advance the offset
// immediately after each call. No command list or argument array is built.
func (l *CmdList) TryIndirectScope(indexed bool, cb CommandBuffer, buffer Buffer, offset DeviceSize, count, stride uint32) bool {
	if l == nil || l.cmds == nil || cb == 0 || buffer == 0 || l.hold || l.Pending() || count == 0 || stride == 0 ||
		uint64(offset) > ^uint64(0)-uint64(count-1)*uint64(stride) {
		return false
	}
	fn := l.cmds.cmdDrawIndirect
	if indexed {
		fn = l.cmds.cmdDrawIndexedIndirect
	}
	if fn == nil {
		return false
	}
	_, err := native.RunScope(indirectScopePC, [6]uintptr{uintptr(fn), uintptr(cb), uintptr(buffer), uintptr(offset), uintptr(count), uintptr(stride)})
	return err == nil
}
