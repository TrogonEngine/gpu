//go:build !(js && wasm)

package wgpu

import (
	"github.com/trogonengine/gpu/internal/encoder"
	"github.com/trogonengine/gpu/internal/resource"
)

// CommandEncoder records GPU commands for later submission.
//
// A command encoder is single-use. After calling Finish(), the encoder
// cannot be used again. Call Device.CreateCommandEncoder() to create a new one.
//
// NOT thread-safe - do not use from multiple goroutines.
//
// The implementation lives in internal/encoder (ADR-070). This declaration is
// the public surface: every method is one delegation, and the descriptors are
// converted to the implementation's handle types at the call boundary.
type CommandEncoder struct {
	impl *encoder.CommandEncoder

	// device is the device that created the encoder. The public pass encoders
	// record the user's commands through it (limits, features, indirect
	// validation) and the encoder reaches it through the internal seam.
	device *Device

	// Used only by the short-lived pass APIs. Ordinary handles never alias these.
	render  *RenderPassEncoder
	compute *ComputePassEncoder
}

// BeginRenderPass begins a render pass.
// The returned RenderPassEncoder records draw commands.
// Call RenderPassEncoder.End() when done.
func (e *CommandEncoder) BeginRenderPass(desc *RenderPassDescriptor) (*RenderPassEncoder, error) {
	return e.beginRenderPass(desc, &RenderPassEncoder{encoder: e})
}

// BeginReusableRenderPass borrows a pass until End. The next reusable
// render pass on this encoder overwrites the returned handle. Do not retain
// it or use it after End. Use BeginRenderPass for independent handles.
func (e *CommandEncoder) BeginReusableRenderPass(desc *RenderPassDescriptor) (*RenderPassEncoder, error) {
	if e.render == nil {
		e.render = &RenderPassEncoder{encoder: e}
	}
	return e.beginRenderPass(desc, e.render)
}

func (e *CommandEncoder) beginRenderPass(desc *RenderPassDescriptor, pass *RenderPassEncoder) (*RenderPassEncoder, error) {
	var converted encoder.RenderPassDescriptor
	if err := e.impl.BeginRenderPassInto(encoderRenderPassDescriptor(desc, &converted, pass.colorOne[:0]), &pass.pass); err != nil {
		return nil, err
	}
	pass.impl = &pass.pass
	return pass, nil
}

// BeginComputePass begins a compute pass.
// The returned ComputePassEncoder records dispatch commands.
// Call ComputePassEncoder.End() when done.
func (e *CommandEncoder) BeginComputePass(desc *ComputePassDescriptor) (*ComputePassEncoder, error) {
	pass, err := e.impl.BeginComputePass(encoderComputePassDescriptor(desc))
	if err != nil {
		return nil, err
	}
	return &ComputePassEncoder{impl: pass}, nil
}

// BeginReusableComputePass borrows a pass until End. The next reusable
// compute pass on this encoder overwrites the returned handle. Do not retain
// it or use it after End. Use BeginComputePass for independent handles.
func (e *CommandEncoder) BeginReusableComputePass(desc *ComputePassDescriptor) (*ComputePassEncoder, error) {
	if e.compute == nil {
		e.compute = new(ComputePassEncoder)
	}
	pass, err := e.impl.BeginComputePassInto(encoderComputePassDescriptor(desc), e.compute.impl)
	if err != nil {
		return nil, err
	}
	e.compute.impl = pass
	return e.compute, nil
}

// CopyBufferToBuffer copies data between buffers.
func (e *CommandEncoder) CopyBufferToBuffer(src *Buffer, srcOffset uint64, dst *Buffer, dstOffset uint64, size uint64) {
	e.impl.CopyBufferToBuffer(encoderBuffer(src), srcOffset, encoderBuffer(dst), dstOffset, size)
}

// CopyTextureToBuffer copies data from a texture to a buffer.
// This is used for GPU-to-CPU readback of rendered content.
func (e *CommandEncoder) CopyTextureToBuffer(src *Texture, dst *Buffer, regions []BufferTextureCopy) {
	var storage [copyRegionsOnStack]encoder.BufferTextureCopy
	e.impl.CopyTextureToBuffer(encoderTexture(src), encoderBuffer(dst), encoderBufferTextureCopies(storage[:0], regions))
}

// CopyTextureToTexture copies data between textures using DMA hardware copy.
// WebGPU spec: GPUCommandEncoder.copyTextureToTexture()
func (e *CommandEncoder) CopyTextureToTexture(src, dst *Texture, regions []TextureCopy) {
	var storage [copyRegionsOnStack]encoder.TextureCopy
	e.impl.CopyTextureToTexture(encoderTexture(src), encoderTexture(dst), encoderTextureCopies(storage[:0], regions))
}

// TransitionTextures records explicit texture barriers.
//
// Copy commands and render passes already transition their textures
// automatically from the state left by earlier commands of the same encoder,
// so explicit barriers are only needed for states the encoder cannot see.
// Each explicit barrier also updates the encoder's tracker: later commands
// transition from the barrier's NewUsage instead of repeating it, on the
// mip levels and array layers of the barrier's Range alone.
//
// A Range count of 0 selects every mip level or array layer from its base
// on. A Range that selects a mip level or array layer its texture does not
// have is a validation error: Finish returns it, and none of the call's
// barriers is recorded.
//
// On Metal, GLES, and software backends the barrier itself is a no-op.
func (e *CommandEncoder) TransitionTextures(barriers []TextureBarrier) {
	e.impl.TransitionTextures(encoderTextureBarriers(barriers))
}

// CopyBufferToTexture copies data from a buffer to a texture.
// WebGPU spec: GPUCommandEncoder.copyBufferToTexture.
func (e *CommandEncoder) CopyBufferToTexture(src *Buffer, dst *Texture, regions []BufferTextureCopy) {
	var storage [copyRegionsOnStack]encoder.BufferTextureCopy
	e.impl.CopyBufferToTexture(encoderBuffer(src), encoderTexture(dst), encoderBufferTextureCopies(storage[:0], regions))
}

// ClearBuffer clears a buffer region to zero.
// WebGPU spec: GPUCommandEncoder.clearBuffer.
//
// The size is explicit: a zero size clears nothing (WebGPU's default of "the
// rest of the buffer" has no Go spelling; pass buffer.Size() - offset).
// Validation follows Rust wgpu-core command/clear.rs clear_buffer and the
// W3C clearBuffer valid usage list; failures are *core.ClearError from Finish.
func (e *CommandEncoder) ClearBuffer(buffer *Buffer, offset, size uint64) {
	e.impl.ClearBuffer(encoderBuffer(buffer), offset, size)
}

// ResolveQuerySet copies query results into a buffer.
func (e *CommandEncoder) ResolveQuerySet(querySet *QuerySet, firstQuery, queryCount uint32, dst *Buffer, dstOffset uint64) {
	e.impl.ResolveQuerySet(encoderQuerySet(querySet), firstQuery, queryCount, encoderBuffer(dst), dstOffset)
}

// DiscardEncoding discards the encoder without producing a command buffer.
// Use this to abandon an in-progress encoding when an error occurs.
// If the encoder was acquired from the pool, it is returned for reuse.
func (e *CommandEncoder) DiscardEncoding() {
	e.impl.DiscardEncoding()
}

// Finish completes command recording and returns a CommandBuffer.
// After calling Finish(), the encoder cannot be used again.
//
// The HAL encoder ownership transfers from the CommandEncoder to the
// CommandBuffer. After GPU completion, Submit() schedules the encoder
// to be reset via ResetAll and returned to the Device's encoder pool.
func (e *CommandEncoder) Finish() (*CommandBuffer, error) {
	cb, err := e.impl.Finish()
	if err != nil {
		return nil, err
	}
	return &CommandBuffer{impl: cb}, nil
}

// CommandBuffer holds recorded GPU commands ready for submission.
// Created by CommandEncoder.Finish().
//
// The implementation lives in internal/encoder (ADR-070); this declaration is
// the public handle.
type CommandBuffer struct {
	impl *encoder.CommandBuffer
}

// Release releases a CommandBuffer that will NOT be submitted to the GPU.
// This returns the HAL encoder to the device pool and drops tracked resource refs.
//
// In normal flow, Submit() takes ownership of the encoder and handles recycling
// after GPU completion. Release() is for error paths and canceled operations
// where the CommandBuffer is discarded without submitting.
//
// Matches Rust wgpu-core InnerCommandEncoder::Drop (command/mod.rs:726-738)
// which always calls reset_all + release_encoder regardless of whether the
// command buffer was submitted.
//
// A CommandBuffer MUST be either Submit()'d or Release()'d. Failing to do
// either leaks the HAL encoder (DX12 ~64KB allocator, Vulkan VkCommandPool).
func (cb *CommandBuffer) Release() {
	if cb == nil {
		return
	}
	cb.impl.Release()
}

// encoderQuerySet maps a public query set wrapper to its resource handle. A
// nil implementation is an absent set: the encoder treats it as one, as the
// pre-move code did.
func encoderQuerySet(qs *QuerySet) *resource.QuerySet {
	if qs == nil {
		return nil
	}
	return qs.impl
}

// encoderRenderPassDescriptor converts a public render pass descriptor to the
// encoder's handle types, field by field. The color attachments go into
// colors when they fit its capacity.
func encoderRenderPassDescriptor(desc *RenderPassDescriptor, out *encoder.RenderPassDescriptor, colors []encoder.RenderPassColorAttachment) *encoder.RenderPassDescriptor {
	if desc == nil {
		return nil
	}
	*out = encoder.RenderPassDescriptor{Label: desc.Label}
	if n := len(desc.ColorAttachments); n > cap(colors) {
		out.ColorAttachments = make([]encoder.RenderPassColorAttachment, n)
	} else if n > 0 {
		out.ColorAttachments = colors[:n]
	}
	for i, ca := range desc.ColorAttachments {
		out.ColorAttachments[i] = encoder.RenderPassColorAttachment{
			View:          encoderTextureView(ca.View),
			ResolveTarget: encoderTextureView(ca.ResolveTarget),
			DepthSlice:    ca.DepthSlice,
			LoadOp:        ca.LoadOp,
			StoreOp:       ca.StoreOp,
			ClearValue:    ca.ClearValue,
		}
	}
	if ds := desc.DepthStencilAttachment; ds != nil {
		out.DepthStencilAttachment = &encoder.RenderPassDepthStencilAttachment{
			View:              encoderTextureView(ds.View),
			DepthLoadOp:       ds.DepthLoadOp,
			DepthStoreOp:      ds.DepthStoreOp,
			DepthClearValue:   ds.DepthClearValue,
			DepthReadOnly:     ds.DepthReadOnly,
			StencilLoadOp:     ds.StencilLoadOp,
			StencilStoreOp:    ds.StencilStoreOp,
			StencilClearValue: ds.StencilClearValue,
			StencilReadOnly:   ds.StencilReadOnly,
		}
	}
	if writes := desc.TimestampWrites; writes != nil {
		out.TimestampWrites = &encoder.RenderPassTimestampWrites{
			QuerySet:                  encoderQuerySet(writes.QuerySet),
			BeginningOfPassWriteIndex: writes.BeginningOfPassWriteIndex,
			EndOfPassWriteIndex:       writes.EndOfPassWriteIndex,
		}
	}
	out.ShadingRate = encoderTextureView(desc.ShadingRate)
	if desc.OcclusionQuerySet != nil {
		out.OcclusionQuerySet = encoderQuerySet(desc.OcclusionQuerySet)
	}
	return out
}

// encoderComputePassDescriptor converts a public compute pass descriptor to
// the encoder's handle types.
func encoderComputePassDescriptor(desc *ComputePassDescriptor) *encoder.ComputePassDescriptor {
	if desc == nil {
		return nil
	}
	out := &encoder.ComputePassDescriptor{Label: desc.Label}
	if writes := desc.TimestampWrites; writes != nil {
		out.TimestampWrites = &encoder.ComputePassTimestampWrites{
			QuerySet:                  encoderQuerySet(writes.QuerySet),
			BeginningOfPassWriteIndex: writes.BeginningOfPassWriteIndex,
			EndOfPassWriteIndex:       writes.EndOfPassWriteIndex,
		}
	}
	return out
}

// setError records a deferred error on the encoder. The public pass encoders
// call it for the errors they detect while recording; the error surfaces at
// Finish.
func (e *CommandEncoder) setError(err error) { e.impl.SetError(err) }

// VulkanStoragePass borrows physical device, device, active command buffer
// and storage images in GENERAL layout. Record must restore GENERAL on all
// images, must not submit, and must leave the command buffer recording.
func (e *CommandEncoder) VulkanStoragePass(textures []*Texture, record func(uintptr, uintptr, uintptr, []uintptr) error) error {
	return encoder.StoragePass(e.impl, false, false, textures, encoderTexture, record)
}

// MetalStoragePass borrows a Metal command buffer and tracked textures
// between encoders. The provider must not commit the command buffer.
func (e *CommandEncoder) MetalStoragePass(textures []*Texture, record func(uintptr, uintptr, uintptr, []uintptr) error) error {
	return encoder.StoragePass(e.impl, true, false, textures, encoderTexture, record)
}

// DX12CopySourcePass lends the command list and read-only resources in COPY_SOURCE.
// The callback must restore all resource states and must not submit the list.
func (e *CommandEncoder) DX12CopySourcePass(textures []*Texture, record func(uintptr, uintptr, uintptr, []uintptr) error) error {
	return encoder.StoragePass(e.impl, false, true, textures, encoderTexture, record)
}
