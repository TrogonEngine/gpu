//go:build js && wasm

package browser

import "syscall/js"

// CommandEncoder wraps a browser GPUCommandEncoder.
type CommandEncoder struct {
	ref_   js.Value
	passes *passScratch
}

// NewCommandEncoder keeps just the receiver. Binding every method on a
// short-lived encoder would retain JS functions until the next Go GC.
func NewCommandEncoder(ref js.Value) *CommandEncoder {
	return &CommandEncoder{ref_: ref}
}

// BeginRenderPass begins a render pass with the given JS descriptor.
// Returns a RenderPassEncoder wrapping the browser GPURenderPassEncoder.
func (e *CommandEncoder) BeginRenderPass(desc js.Value) *RenderPassEncoder {
	jsPass := e.ref_.Call("beginRenderPass", desc)
	return NewRenderPassEncoder(jsPass)
}

// BeginComputePass begins a compute pass with the given JS descriptor.
// Returns a ComputePassEncoder wrapping the browser GPUComputePassEncoder.
func (e *CommandEncoder) BeginComputePass(desc js.Value) *ComputePassEncoder {
	jsPass := e.ref_.Call("beginComputePass", desc)
	return NewComputePassEncoder(jsPass)
}

// CopyBufferToBuffer records a buffer-to-buffer copy command.
// Matches Rust wgpu: copy_buffer_to_buffer_with_f64_and_f64_and_f64.
func (e *CommandEncoder) CopyBufferToBuffer(src js.Value, srcOffset uint64, dst js.Value, dstOffset uint64, size uint64) {
	e.ref_.Call("copyBufferToBuffer", src, float64(srcOffset), dst, float64(dstOffset), float64(size))
}

// CopyBufferToTexture records a buffer-to-texture copy command.
// source = GPUTexelCopyBufferInfo, destination = GPUTexelCopyTextureInfo, copySize = GPUExtent3DDict.
func (e *CommandEncoder) CopyBufferToTexture(source, destination, copySize js.Value) {
	e.ref_.Call("copyBufferToTexture", source, destination, copySize)
}

// CopyTextureToBuffer records a texture-to-buffer copy command.
// source = GPUTexelCopyTextureInfo, destination = GPUTexelCopyBufferInfo, copySize = GPUExtent3DDict.
func (e *CommandEncoder) CopyTextureToBuffer(source, destination, copySize js.Value) {
	e.ref_.Call("copyTextureToBuffer", source, destination, copySize)
}

// CopyTextureToTexture records a texture-to-texture copy command.
// source = GPUTexelCopyTextureInfo, destination = GPUTexelCopyTextureInfo, copySize = GPUExtent3DDict.
func (e *CommandEncoder) CopyTextureToTexture(source, destination, copySize js.Value) {
	e.ref_.Call("copyTextureToTexture", source, destination, copySize)
}

// ClearBuffer clears a buffer region to zero.
func (e *CommandEncoder) ClearBuffer(buffer js.Value, offset, size uint64) {
	e.ref_.Call("clearBuffer", buffer, float64(offset), float64(size))
}

// Finish completes command recording and returns a CommandBuffer.
// An optional descriptor (or js.Undefined()) can be passed for the label.
func (e *CommandEncoder) Finish(desc js.Value) *CommandBuffer {
	var jsBuf js.Value
	if desc.IsUndefined() || desc.IsNull() {
		jsBuf = e.ref_.Call("finish")
	} else {
		jsBuf = e.ref_.Call("finish", desc)
	}
	return &CommandBuffer{ref_: jsBuf}
}

// Ref returns the underlying GPUCommandEncoder js.Value.
func (e *CommandEncoder) Ref() js.Value {
	return e.ref_
}

// CommandBuffer wraps a browser GPUCommandBuffer.
// A command buffer is an opaque handle to recorded GPU commands, ready for
// submission via Queue.Submit.
type CommandBuffer struct {
	// ref_ is the GPUCommandBuffer JavaScript object.
	ref_ js.Value
}

// Ref returns the underlying GPUCommandBuffer js.Value.
func (cb *CommandBuffer) Ref() js.Value {
	return cb.ref_
}
