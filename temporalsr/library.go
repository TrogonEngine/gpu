//go:build (linux && amd64) || (windows && amd64) || (darwin && (arm64 || amd64))

// Package temporalsr loads explicitly selected native super-resolution bridges.
package temporalsr

import (
	"errors"
	"fmt"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
	"github.com/trogonengine/gpu/fsr3"
)

// Library owns a bridge, never the borrowed instance or frame handles.
type Library struct {
	handle, fn unsafe.Pointer
	name       string
	instance   uint64
	cif        types.CallInterface
}

func open(path, symbol string, instance uint64) (*Library, error) {
	if !filepath.IsAbs(path) || strings.IndexByte(path, 0) >= 0 {
		return nil, fmt.Errorf("temporalsr: expected absolute provider path")
	}
	h, err := ffi.LoadLibrary(path)
	if err != nil {
		return nil, err
	}
	l := &Library{handle: h, name: symbol, instance: instance}
	l.fn, err = ffi.GetSymbol(h, symbol)
	if err == nil {
		err = ffi.PrepareCallInterface(&l.cif, types.DefaultCall, types.SInt32TypeDescriptor, []*types.TypeDescriptor{types.PointerTypeDescriptor, types.UInt64TypeDescriptor, types.UInt64TypeDescriptor})
	}
	if err != nil {
		_ = l.Close()
		return nil, err
	}
	return l, nil
}

// Open resolves a trusted bridge. Vulkan providers borrow the instance until Close.
func Open(path, name string, instance uintptr) (*Library, error) {
	switch name {
	case "dlss", "dlssd", "dlssg", "xess":
		if instance == 0 {
			return nil, fmt.Errorf("temporalsr: missing Vulkan instance")
		}
	case "metalfx":
	default:
		return nil, fmt.Errorf("temporalsr: unknown provider %q", name)
	}
	return open(path, "trogon_"+name, uint64(instance))
}

func (l *Library) invoke(p unsafe.Pointer, size, instance uint64) error {
	if l == nil || l.fn == nil || p == nil {
		return fmt.Errorf("temporalsr: missing bridge or call data")
	}
	// Reserve one return register for the 32-bit status on supported little-endian targets.
	var result [2]int32
	_, err := ffi.CallFunction(&l.cif, l.fn, unsafe.Pointer(&result[0]), []unsafe.Pointer{unsafe.Pointer(&p), unsafe.Pointer(&size), unsafe.Pointer(&instance)}) // #nosec G103 -- synchronous ABI borrows three typed arguments and one return register
	runtime.KeepAlive(p)
	if err != nil {
		return err
	}
	if result[0] == -1005 {
		return fmt.Errorf("%s: SDK reports feature unavailable: %w", l.name, errors.ErrUnsupported)
	}
	if result[0] != 0 {
		return fmt.Errorf("%s: SDK status %d", l.name, result[0])
	}
	return nil
}

// Call records one frame, or releases the per-view context when Command is zero.
func (l *Library) Call(f *fsr3.Frame) error {
	if l == nil {
		return fmt.Errorf("temporalsr: missing bridge")
	}
	return l.invoke(unsafe.Pointer(f), uint64(unsafe.Sizeof(*f)), l.instance) // #nosec G103 -- fixed Frame layout and size checked against the native ABI
}

func (l *Library) vulkanInstance() uint64 { return l.instance }

// Close unloads the bridge after all per-view states have been released.
func (l *Library) Close() error {
	if l == nil || l.handle == nil {
		return nil
	}
	err := ffi.FreeLibrary(l.handle)
	l.handle, l.fn = nil, nil
	return err
}

// Reconstruct lends three additional linear images and the camera matrices
// to the DLSS Ray Reconstruction entry point. The C ABI embeds Frame first.
func (l *Library) Reconstruct(f *fsr3.Frame, guides [3]uint64, view, projection [16]float32) error {
	if l == nil || f == nil {
		return fmt.Errorf("temporalsr: missing reconstruction frame")
	}
	data := struct {
		Base             fsr3.Frame
		Guides           [3]uint64
		View, Projection [16]float32
	}{*f, guides, view, projection}
	// Match the layout of Reconstruction in the DLSS bridge before passing it to C.
	if unsafe.Sizeof(data) != 336 || unsafe.Offsetof(data.Guides) != 184 || unsafe.Offsetof(data.View) != 208 || unsafe.Offsetof(data.Projection) != 272 {
		return fmt.Errorf("temporalsr: unexpected reconstruction frame layout")
	}
	err := l.invoke(unsafe.Pointer(&data), uint64(unsafe.Sizeof(data)), l.instance) // #nosec G103 -- synchronous call borrows the layout-checked frame and inline arrays
	*f = data.Base
	return err
}
