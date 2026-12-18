//go:build linux && !android && (amd64 || arm64) && !goffi_static

package vulkan

import (
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
)

var keepTLS sync.Once

// keepDriverTLS holds one reference to NVIDIA's already loaded TLS helper.
// Repeatedly unloading and reloading that small DSO can exhaust glibc's static
// TLS space even when every Vulkan instance was destroyed. Do this while the
// adapter is still live. The driver, devices and instances remain releasable.
func keepDriverTLS(info gputypes.AdapterInfo) {
	if name := tlsName(info); name != "" {
		keepTLS.Do(func() { retainLoaded(name) })
	}
}

func tlsName(info gputypes.AdapterInfo) string {
	if info.Backend != gputypes.BackendVulkan || info.VendorID != 0x10de || info.Driver != "NVIDIA" {
		return ""
	}
	parts := strings.Split(info.DriverInfo, ".")
	if len(parts) < 2 || len(parts) > 4 {
		return ""
	}
	for _, p := range parts {
		if len(p) == 0 || len(p) > 5 || strings.Trim(p, "0123456789") != "" {
			return ""
		}
	}
	return "libnvidia-tls.so." + info.DriverInfo
}

// RTLD_NOLOAD is essential. Never search for or load a new driver library.
// Failure to find this optional helper leaves the usual loader policy intact.
func retainLoaded(name string) bool {
	const lazyNoLoad = 1 | 4 // RTLD_LAZY | RTLD_NOLOAD on Linux amd64 and arm64
	fn, err := ffi.GetSymbol(nil, "dlopen")
	if err != nil {
		return false
	}
	var call types.CallInterface
	if ffi.PrepareCallInterface(&call, types.DefaultCall, types.PointerTypeDescriptor, []*types.TypeDescriptor{
		types.PointerTypeDescriptor, types.SInt32TypeDescriptor,
	}) != nil {
		return false
	}
	buf := []byte(name + "\x00")
	arg, flags := unsafe.Pointer(&buf[0]), int32(lazyNoLoad)
	var handle unsafe.Pointer
	_, err = ffi.CallFunction(&call, fn, unsafe.Pointer(&handle), []unsafe.Pointer{unsafe.Pointer(&arg), unsafe.Pointer(&flags)})
	runtime.KeepAlive(buf)
	return err == nil && handle != nil
}
