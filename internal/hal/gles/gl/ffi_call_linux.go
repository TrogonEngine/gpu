// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build linux && !(js && wasm)

package gl

import (
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
)

// callNumbers calls a GL function that returns nothing and whose arguments
// are all numbers. args points to each of them, as goffi expects.
//
// ffi.CallFunction makes args escape, so every argument and args itself were
// heap objects: 3 to 4 per draw or bind once the allocator had merged the
// small ones. goffi needs that only for memory C reads through a pointer
// argument, which must not move with the goroutine stack. The numbers are
// copied into registers by Go code, and none of their addresses reaches C, so
// they can stay on the caller's stack (internal/hal/vulkan/vk/ffi_call.go
// explains it at length and does the same for Vulkan).
//
// A function that takes a pointer to Go memory must use ffi.CallFunction. A
// buffer offset passed in a pointer argument is a number.
func callNumbers(cif *types.CallInterface, fn unsafe.Pointer, args []unsafe.Pointer) {
	hidden := unsafe.Slice((*unsafe.Pointer)(noescape(unsafe.Pointer(unsafe.SliceData(args)))), len(args))
	_, _ = ffi.CallFunction(cif, fn, nil, hidden)
}

// noescape returns p and hides it from escape analysis, as runtime.noescape
// does. It must not call anything: a call can move the stack while the
// address is held as a uintptr. So it has no stack check, and checkptr, which
// -race turns on, is off here.
//
//go:nosplit
//go:nocheckptr
func noescape(p unsafe.Pointer) unsafe.Pointer {
	x := uintptr(p)
	return *(*unsafe.Pointer)(unsafe.Pointer(&x))
}
