//go:build !(js && wasm)

package vulkan

import (
	"unsafe"

	"github.com/trogonengine/goffi/ffi"
	"github.com/trogonengine/goffi/types"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// SetHDR10Peak sends static mastering data once per swapchain and peak.
// Leave MaxFALL unspecified since the frame average is not measured.
func (d *Device) SetHDR10Peak(peak float32) {
	if !d.supportsHDRMetadata || d.queue == nil || !(peak > 0 && peak <= 10000) {
		return
	}
	d.queue.mu.Lock()
	defer d.queue.mu.Unlock()
	for _, s := range d.queue.activeSwapchains {
		if s.format != vk.FormatA2b10g10r10UnormPack32 || s.hdrPeak == peak || s.handle == 0 {
			continue
		}
		proc := vk.GetDeviceProcAddr(d.handle, "vkSetHdrMetadataEXT")
		if proc == nil {
			return
		}
		var cif types.CallInterface
		ptr := types.PointerTypeDescriptor
		if ffi.PrepareCallInterface(&cif, types.DefaultCall, types.VoidTypeDescriptor, []*types.TypeDescriptor{ptr, types.UInt32TypeDescriptor, ptr, ptr}) != nil {
			return
		}
		info := vk.HdrMetadataEXT{SType: vk.StructureTypeHdrMetadataExt,
			DisplayPrimaryRed: vk.XYColorEXT{X: .708, Y: .292}, DisplayPrimaryGreen: vk.XYColorEXT{X: .170, Y: .797},
			DisplayPrimaryBlue: vk.XYColorEXT{X: .131, Y: .046}, WhitePoint: vk.XYColorEXT{X: .3127, Y: .3290},
			MaxLuminance: peak, MaxContentLightLevel: peak}
		n, swap, data := uint32(1), &s.handle, &info
		if _, err := ffi.CallFunction(&cif, proc, nil, []unsafe.Pointer{unsafe.Pointer(&d.handle), unsafe.Pointer(&n), unsafe.Pointer(&swap), unsafe.Pointer(&data)}); err == nil {
			s.hdrPeak = peak
		}
	}
}
