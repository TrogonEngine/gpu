//go:build !(js && wasm)

package hal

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
