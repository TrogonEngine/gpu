//go:build !(js && wasm)

package encoder

import "github.com/trogonengine/gpu/internal/resource"

// RenderPassDescriptor describes a render pass.
type RenderPassDescriptor struct {
	Label                  string
	ColorAttachments       []RenderPassColorAttachment
	DepthStencilAttachment *RenderPassDepthStencilAttachment
	TimestampWrites        *RenderPassTimestampWrites
	// OcclusionQuerySet is the occlusion query set the pass's occlusion
	// queries write (optional).
	OcclusionQuerySet *resource.QuerySet
	// ShadingRate holds the shading rate of each tile (optional).
	ShadingRate *resource.TextureView
}

// RenderPassTimestampWrites describes timestamp query writes at render pass boundaries.
type RenderPassTimestampWrites struct {
	QuerySet                  *resource.QuerySet
	BeginningOfPassWriteIndex *uint32
	EndOfPassWriteIndex       *uint32
}

// ComputePassDescriptor describes a compute pass.
type ComputePassDescriptor struct {
	Label string
	// TimestampWrites, when set, writes timestamps at the pass boundaries.
	TimestampWrites *ComputePassTimestampWrites
}

// ComputePassTimestampWrites describes timestamp query writes at compute pass
// boundaries (WebGPU GPUComputePassTimestampWrites).
type ComputePassTimestampWrites struct {
	QuerySet                  *resource.QuerySet
	BeginningOfPassWriteIndex *uint32
	EndOfPassWriteIndex       *uint32
}
