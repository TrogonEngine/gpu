package xefg

import (
	"errors"
	"fmt"
	"path/filepath"
	"unsafe"

	"golang.org/x/sys/windows"
)

const supported = true

// Binary layouts from xefg_swapchain_d3d12.h, packed to eight bytes.
type initParams struct {
	Chain                                                          uintptr
	Flags, MaxFrames, CreateMask, VisibleMask                      uint32
	BufferHeap, BufferOffset, TextureHeap, TextureOffset, Pipeline uint64
	UI                                                             uint32
}
type resourceData struct {
	Kind, Validity, X, Y, Width, Height uint32
	Resource                            uintptr
	State                               uint32
}

type native struct {
	fg, ll       uintptr
	fgDLL, llDLL *windows.DLL
	fn           map[string]*windows.Proc
}

func (n *native) load(dir, file string, names ...string) (*windows.DLL, error) {
	dll, err := windows.LoadDLL(filepath.Join(dir, file))
	if err != nil {
		return nil, err
	}
	for _, name := range names {
		p, e := dll.FindProc(name)
		if e != nil {
			_ = dll.Release()
			return nil, e
		}
		n.fn[name] = p
	}
	return dll, nil
}

//go:uintptrescapes
func (n *native) call(name string, args ...uintptr) error {
	result, _, _ := n.fn[name].Call(args...)
	if v := int32(result); v < 0 || v == 4 || v == 6 { // #nosec G115 -- both SDKs return signed 32-bit status in the low half of the Windows return register
		return fmt.Errorf("xefg: %s returned %d", name, v)
	}
	return nil
}

func open(dir string, device, queue, desc, factory, iid unsafe.Pointer, hwnd uintptr) (driver, unsafe.Pointer, error) {
	if unsafe.Sizeof(initParams{}) != 72 || unsafe.Sizeof(resourceData{}) != 40 || unsafe.Sizeof(Constants{}) != 152 || unsafe.Sizeof(Status{}) != 12 {
		return nil, nil, fmt.Errorf("xefg: unexpected SDK layout")
	}
	n := &native{fn: make(map[string]*windows.Proc)}
	ok := false
	defer func() {
		if !ok {
			_ = n.close()
		}
	}()
	var err error
	n.llDLL, err = n.load(dir, "libxell.dll", "xellD3D12CreateContext", "xellSetSleepMode", "xellAddMarkerData", "xellSleep", "xellDestroyContext")
	if err != nil {
		return nil, nil, err
	}
	n.fgDLL, err = n.load(dir, "libxess_fg.dll", "xefgSwapChainD3D12CreateContext", "xefgSwapChainSetLatencyReduction", "xefgSwapChainD3D12InitFromSwapChainDesc", "xefgSwapChainD3D12GetSwapChainPtr", "xefgSwapChainSetUiCompositionState", "xefgSwapChainSetEnabled", "xefgSwapChainD3D12TagFrameResource", "xefgSwapChainTagFrameConstants", "xefgSwapChainSetPresentId", "xefgSwapChainGetLastPresentStatus", "xefgSwapChainDestroy")
	if err != nil {
		return nil, nil, err
	}
	if err := n.call("xellD3D12CreateContext", uintptr(device), uintptr(unsafe.Pointer(&n.ll))); err != nil { // #nosec G103 -- XeLL writes a single opaque handle before returning
		return nil, nil, err
	}
	mode := [2]uint32{0, 1}
	if err := n.call("xellSetSleepMode", n.ll, uintptr(unsafe.Pointer(&mode))); err != nil { // #nosec G103 -- XeLL reads two inline uint32 mode fields during the call
		return nil, nil, err
	}
	if err := n.call("xefgSwapChainD3D12CreateContext", uintptr(device), uintptr(unsafe.Pointer(&n.fg))); err != nil { // #nosec G103 -- XeSS writes a single opaque handle before returning
		return nil, nil, err
	}
	if err := n.call("xefgSwapChainSetLatencyReduction", n.fg, n.ll); err != nil {
		return nil, nil, err
	}
	// The renderer supplies a matching pre-UI color image. The proxy sees
	// the composed backbuffer on Present and handles pacing and UI separation.
	p := initParams{MaxFrames: 1, CreateMask: 1, VisibleMask: 1, UI: 4}
	if err := n.call("xefgSwapChainD3D12InitFromSwapChainDesc", n.fg, hwnd, uintptr(desc), 0, uintptr(queue), uintptr(factory), uintptr(unsafe.Pointer(&p))); err != nil { // #nosec G103 -- the SDK reads the size-checked initParams during swapchain creation
		return nil, nil, err
	}
	if err := n.call("xefgSwapChainSetUiCompositionState", n.fg, 1); err != nil {
		return nil, nil, err
	}
	if err := n.enable(false); err != nil {
		return nil, nil, err
	}
	var proxy unsafe.Pointer
	if err := n.call("xefgSwapChainD3D12GetSwapChainPtr", n.fg, uintptr(iid), uintptr(unsafe.Pointer(&proxy))); err != nil { // #nosec G103 -- the out parameter receives one COM interface pointer
		return nil, nil, err
	}
	if proxy == nil {
		return nil, nil, fmt.Errorf("xefg: missing proxy")
	}
	ok = true
	return n, proxy, nil
}

func (n *native) enable(on bool) error {
	var value uintptr
	if on {
		value = 1
	}
	return n.call("xefgSwapChainSetEnabled", n.fg, value)
}
func (n *native) sleep(id uint32) error { return n.call("xellSleep", n.ll, uintptr(id)) }
func (n *native) mark(id, marker uint32) error {
	return n.call("xellAddMarkerData", n.ll, uintptr(id), uintptr(marker))
}
func (n *native) presentID(id uint32) error {
	return n.call("xefgSwapChainSetPresentId", n.fg, uintptr(id))
}
func (n *native) status() (Status, error) {
	var st Status
	err := n.call("xefgSwapChainGetLastPresentStatus", n.fg, uintptr(unsafe.Pointer(&st))) // #nosec G103 -- the SDK writes one size-checked status record
	return st, err
}
func (n *native) tag(id uint32, cmd uintptr, in Inputs) error {
	for i, tex := range [...]uintptr{in.HUDLess, in.Depth, in.Motion} {
		// RV_ONLY_NOW copies while recording. All three arrive in COPY_SOURCE.
		d := resourceData{Kind: uint32(i), Validity: 1, Width: in.RenderWidth, Height: in.RenderHeight, Resource: tex, State: 0x800}
		if i == 0 {
			d.Width, d.Height = in.Width, in.Height
		}
		if err := n.call("xefgSwapChainD3D12TagFrameResource", n.fg, cmd, uintptr(id), uintptr(unsafe.Pointer(&d))); err != nil { // #nosec G103 -- the SDK copies the size-checked resource record while recording
			return err
		}
	}
	return n.call("xefgSwapChainTagFrameConstants", n.fg, uintptr(id), uintptr(unsafe.Pointer(&in.Constants))) // #nosec G103 -- the SDK copies the inline frame constants during this call
}
func (n *native) close() error {
	var err error
	if n.fg != 0 {
		err = n.call("xefgSwapChainDestroy", n.fg)
	}
	if n.ll != 0 {
		err = errors.Join(err, n.call("xellDestroyContext", n.ll))
	}
	if n.fgDLL != nil {
		err = errors.Join(err, n.fgDLL.Release())
	}
	if n.llDLL != nil {
		err = errors.Join(err, n.llDLL.Release())
	}
	return err
}
