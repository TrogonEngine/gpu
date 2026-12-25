//go:build linux && !android && (amd64 || arm64)

package vulkan

import (
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
)

// Memory that C code has freed goes back to the system, also when a block that
// is still in use lies above it.
func TestReturnDriverHeap(t *testing.T) {
	if mallocTrim() == nil {
		t.Skip("the C library has no malloc_trim")
	}
	runtime.LockOSThread() // one thread, one heap
	defer runtime.UnlockOSThread()
	lib, err := ffi.LoadLibrary("libc.so.6")
	if err != nil {
		t.Fatal(err)
	}
	symbol := func(name string) unsafe.Pointer {
		fn, err := ffi.GetSymbol(lib, name)
		if err != nil {
			t.Fatal(err)
		}
		return fn
	}
	malloc, memset, free := symbol("malloc"), symbol("memset"), symbol("free")
	pointer, size, number := types.PointerTypeDescriptor, types.UInt64TypeDescriptor, types.SInt32TypeDescriptor
	var takesSize, fills, takesPointer types.CallInterface
	for _, c := range []struct {
		cif  *types.CallInterface
		ret  *types.TypeDescriptor
		args []*types.TypeDescriptor
	}{
		{&takesSize, pointer, []*types.TypeDescriptor{size}},
		{&fills, pointer, []*types.TypeDescriptor{pointer, number, size}},
		{&takesPointer, types.VoidTypeDescriptor, []*types.TypeDescriptor{pointer}},
	} {
		if err := ffi.PrepareCallInterface(c.cif, types.DefaultCall, c.ret, c.args); err != nil {
			t.Fatal(err)
		}
	}
	call := func(cif *types.CallInterface, fn, ret unsafe.Pointer, args ...unsafe.Pointer) {
		if _, err := ffi.CallFunction(cif, fn, ret, args); err != nil {
			t.Fatal(err)
		}
	}
	const blocks, each = 1024, uint64(64 << 10) // 64 MB, below the size that glibc maps alone
	var held [blocks]uintptr
	for i := range held {
		n, value := each, int32(1)
		call(&takesSize, malloc, unsafe.Pointer(&held[i]), unsafe.Pointer(&n))
		if held[i] == 0 {
			t.Fatal("malloc failed")
		}
		var ret uintptr
		call(&fills, memset, unsafe.Pointer(&ret), unsafe.Pointer(&held[i]), unsafe.Pointer(&value), unsafe.Pointer(&n))
	}
	for i := range blocks - 1 { // the last one stays, and keeps the heap from shrinking
		call(&takesPointer, free, nil, unsafe.Pointer(&held[i]))
	}
	before := anonymousMemory(t)
	returnDriverHeap()
	after := anonymousMemory(t)
	call(&takesPointer, free, nil, unsafe.Pointer(&held[blocks-1]))
	if before-after < 48<<10 {
		t.Errorf("%d kB before and %d kB after, want 64 MB less", before, after)
	}
}

// anonymousMemory returns what this process keeps in memory, in kB.
func anonymousMemory(t *testing.T) int {
	t.Helper()
	status, err := os.ReadFile("/proc/self/status")
	if err != nil {
		t.Skip(err)
	}
	for line := range strings.Lines(string(status)) {
		if f := strings.Fields(line); len(f) == 3 && f[0] == "RssAnon:" {
			n, err := strconv.Atoi(f[1])
			if err != nil {
				t.Fatal(err)
			}
			return n
		}
	}
	t.Skip("no RssAnon")
	return 0
}
