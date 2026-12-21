//go:build linux && amd64

package fsr3

import (
	"fmt"
	"path/filepath"
	"runtime"
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
)

// Library holds one open native provider. Close it after releasing all frames.
type Library struct {
	handle, sym unsafe.Pointer
	cif         types.CallInterface
}

// Open loads an explicitly trusted provider by absolute path.
func Open(path string) (*Library, error) {
	if !filepath.IsAbs(path) {
		return nil, fmt.Errorf("fsr3: expected absolute provider library path")
	}
	h, err := ffi.LoadLibrary(path)
	if err != nil {
		return nil, err
	}
	l := &Library{handle: h}
	l.sym, err = ffi.GetSymbol(h, "trogon_fsr3")
	if err == nil {
		err = ffi.PrepareCallInterface(&l.cif, types.DefaultCall, types.SInt32TypeDescriptor, []*types.TypeDescriptor{types.PointerTypeDescriptor, types.UInt64TypeDescriptor})
	}
	if err != nil {
		_ = l.Close()
		return nil, err
	}
	return l, nil
}

// Call runs one synchronous dispatch. A zero command releases the frame state.
func (l *Library) Call(f *Frame) error {
	p, size := unsafe.Pointer(f), uint64(unsafe.Sizeof(*f)) // #nosec G103 -- fixed native ABI, size checked by both sides
	// The ABI returns an int32. Reserve a whole return register on little-endian amd64.
	var result [2]int32
	_, err := ffi.CallFunction(&l.cif, l.sym, unsafe.Pointer(&result[0]), []unsafe.Pointer{unsafe.Pointer(&p), unsafe.Pointer(&size)}) // #nosec G103 -- the synchronous call borrows these typed arguments
	runtime.KeepAlive(f)
	if err != nil {
		return err
	}
	if result[0] != 0 {
		return fmt.Errorf("fsr3: native dispatch returned %d", result[0])
	}
	return nil
}

// Close unloads the native provider.
func (l *Library) Close() error { return ffi.FreeLibrary(l.handle) }
