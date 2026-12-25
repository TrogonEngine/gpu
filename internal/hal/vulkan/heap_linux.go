//go:build linux && !android && (amd64 || arm64)

package vulkan

import (
	"sync"
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
)

// returnDriverHeap asks the C library to give the memory that a driver has
// freed back to the system.
//
// A driver compiles pipelines on several threads, and glibc keeps a heap for
// each. After the device is destroyed those heaps are free but still count as
// used: 720 MB on an NVIDIA driver, once more for nearly every device that a
// program loses and replaces. Another C library has no malloc_trim, and then
// this does nothing.
func returnDriverHeap() {
	trim := mallocTrim()
	if trim == nil {
		return
	}
	var pad uintptr
	var released int32
	_, _ = ffi.CallFunction(&trim.cif, trim.fn, unsafe.Pointer(&released), []unsafe.Pointer{unsafe.Pointer(&pad)})
}

type trimFunc struct {
	fn  unsafe.Pointer
	cif types.CallInterface
}

var mallocTrim = sync.OnceValue(func() *trimFunc {
	lib, err := ffi.LoadLibrary("libc.so.6")
	if err != nil {
		return nil
	}
	fn, err := ffi.GetSymbol(lib, "malloc_trim")
	if err != nil {
		return nil
	}
	t := &trimFunc{fn: fn}
	if ffi.PrepareCallInterface(&t.cif, types.DefaultCall, types.SInt32TypeDescriptor, []*types.TypeDescriptor{types.UInt64TypeDescriptor}) != nil {
		return nil
	}
	return t
})
