package temporalsr

import (
	"fmt"
	"unsafe"
)

// FrameGeneration is one call of a bridge that makes the picture between two
// frames (trogon_dlssg). Its layout is that of struct Generation in the header
// of the bridge. The images are lent in the general layout, for the call only.
//
// The matrices hold no jitter. Each is stored column after column for a column
// vector on its right, which in memory is the same as row after row for a row
// vector on its left. Depth is 0 near and 1 far, with a finite far plane, and
// ViewToClip agrees with it.
type FrameGeneration struct {
	State, GPU, Device, Command uint64
	// Images are the finished frame, its depth, the motion to the last frame in
	// UV, the frame without what is drawn over it, and the result.
	Images                    [5]uint64
	Index                     uint64
	Width, Height             uint32 // of the first, the fourth and the last image
	RenderWidth, RenderHeight uint32 // of depth and motion
	Count, Step               uint32 // pictures to make for this frame, and which, from 1
	Reset, HDR                uint32 // Reset: the frame does not follow the last one
	JitterX, JitterY          float32
	NearZ, FarZ, FOV, Aspect  float32 // FOV is vertical, in radians
	ViewToClip, ClipToView    [16]float32
	ClipToPrev, PrevToClip    [16]float32
	Eye, Up, Right, Forward   [3]float32
}

// Generate records the work for one picture, or releases the per-view context
// when Command is zero.
func (l *Library) Generate(f *FrameGeneration) error {
	if l == nil {
		return fmt.Errorf("temporalsr: missing bridge")
	}
	return l.invoke(unsafe.Pointer(f), uint64(unsafe.Sizeof(*f)), l.vulkanInstance()) // #nosec G103 -- fixed layout and size checked against the native ABI
}

// PrepareDLSSG adds what DLSS Frame Generation needs to the Vulkan instances
// and devices created until the returned function is called. Call that function
// after device creation, also when it fails.
func PrepareDLSSG(path string) (func(), error) { return prepare(path, "trogon_dlssg_requirements") }
