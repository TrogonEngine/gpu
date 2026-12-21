// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"runtime"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// maxPushConstantSize is the push constant size the adapter reports.
const maxPushConstantSize = 4096

// pushConstantState holds a pass's push constants. Metal has no push
// constants: each stage whose pipeline layout has some reads them from a
// buffer slot (mslmap.StageLayout.ImmediatesSlot), which the encoder fills
// with set*Bytes before a draw or dispatch after they or the pipeline
// changed, as Rust wgpu-hal does (metal/command.rs set_push_constants).
type pushConstantState struct {
	data  []byte
	dirty bool
}

// set copies data to offset. Core keeps offset+len(data) within
// maxPushConstantSize.
func (s *pushConstantState) set(offset uint32, data []byte) {
	end := int(offset) + len(data)
	if end > maxPushConstantSize {
		return
	}
	if end > len(s.data) {
		s.data = append(s.data, make([]byte, end-len(s.data))...)
	}
	copy(s.data[offset:], data)
	s.dirty = true
}

// SetPushConstants stores push constants until the next draw sends them.
func (e *RenderPassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, offset uint32, data []byte) {
	e.pushConstants.set(offset, data)
}

// SetPushConstants stores push constants until the next dispatch sends them.
func (e *ComputePassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, offset uint32, data []byte) {
	e.pushConstants.set(offset, data)
}

// bindPushConstants sends the push constants to the vertex and fragment
// slots of the current pipeline's layout.
func (e *RenderPassEncoder) bindPushConstants() {
	s := &e.pushConstants
	if !s.dirty || len(s.data) == 0 || e.raw == 0 || e.pipeline == nil {
		return
	}
	s.dirty = false
	layout := e.pipeline.layout
	if slot := layout.stage(stageVertex).ImmediatesSlot; slot >= 0 {
		_ = msgSendSetBytes(e.raw, Sel("setVertexBytes:length:atIndex:"),
			unsafe.Pointer(&s.data[0]), NSUInteger(len(s.data)), NSUInteger(slot))
	}
	if slot := layout.stage(stageFragment).ImmediatesSlot; slot >= 0 {
		_ = msgSendSetBytes(e.raw, Sel("setFragmentBytes:length:atIndex:"),
			unsafe.Pointer(&s.data[0]), NSUInteger(len(s.data)), NSUInteger(slot))
	}
	runtime.KeepAlive(s.data)
}

// bindPushConstants sends the push constants to the compute slot of the
// current pipeline's layout.
func (e *ComputePassEncoder) bindPushConstants() {
	s := &e.pushConstants
	if !s.dirty || len(s.data) == 0 || e.raw == 0 || e.pipeline == nil {
		return
	}
	s.dirty = false
	if slot := e.pipeline.layout.stage(stageCompute).ImmediatesSlot; slot >= 0 {
		_ = msgSendSetBytes(e.raw, Sel("setBytes:length:atIndex:"),
			unsafe.Pointer(&s.data[0]), NSUInteger(len(s.data)), NSUInteger(slot))
	}
	runtime.KeepAlive(s.data)
}
