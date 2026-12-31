//go:build !(js && wasm)

package hal

import "unsafe"

// RayHitBytes is the size of a single uint4 in the hit buffer.
const RayHitBytes = uint64(unsafe.Sizeof([4]uint32{}))

// RayInputBytes borrows the tightly packed float4 pairs for a synchronous
// upload. The caller has validated the batch size and must keep the ray
// data unchanged until the upload returns.
func RayInputBytes(rays [][8]float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(rays))), len(rays)*int(unsafe.Sizeof([8]float32{})))
}

// CopyRayHits detaches results from a completed readback before unmapping.
// The mapping must cover count * RayHitBytes bytes.
func (m BufferMapping) CopyRayHits(count uint32) [][4]uint32 {
	return append([][4]uint32(nil), unsafe.Slice((*[4]uint32)(m.Ptr), count)...)
}

// RayBatch holds device resources for a single, synchronous closest-hit dispatch.
// Rays contains two float4s per ray. Hits receives a uint4 per ray. Both
// buffers and the scene stay live until the command buffer has completed.
type RayBatch struct {
	Scene                AccelerationStructure
	Rays, Hits, Readback Buffer
	Count                uint32
	WriteFreshBuffer     func(Buffer, uint64, []byte) error
}

// RayPipelineDevice is optional even on devices that support ray queries.
// EncodeRayBatch records a dispatch and copies Hits to Readback for host access.
// Call release after completion or after discarding the recording on error.
type RayPipelineDevice interface {
	SupportsRayPipeline() bool
	EncodeRayBatch(CommandEncoder, RayBatch) (release func(), err error)
}
