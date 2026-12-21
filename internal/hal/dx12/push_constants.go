// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"encoding/binary"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// maxPushConstantSize is the push constant size the adapter reports, Rust
// wgpu-hal's D3D12 limit: 32 root constants, half of the 64 DWORDs a root
// signature holds.
const maxPushConstantSize = 128

// pushConstantRoot is where a pipeline layout's push constants live: root
// constants at root parameter index holding the first words push constant
// words. naga reads the var<immediate> struct from word 0 of the root
// constants, so they start at push constant byte 0 even when no range does,
// as in Rust wgpu-hal (dx12/device.rs create_pipeline_layout). words 0 means
// no push constants.
type pushConstantRoot struct {
	index int
	words uint32
}

// pushConstantWords returns the words up to the end of the last range.
func pushConstantWords(ranges []hal.PushConstantRange) uint32 {
	var end uint32
	for _, r := range ranges {
		end = max(end, r.Range.End)
	}
	return (end + 3) / 4
}

// pushConstantState holds a pass's push constants. Root arguments are lost
// when SetPipeline sets the root signature again, so the pass keeps the
// values and writes them before the next draw or dispatch, as Rust wgpu-hal
// keeps constant_data and writes it in update_root_elements.
type pushConstantState struct {
	data  [maxPushConstantSize / 4]uint32
	dirty bool
}

// set copies data to the words from offset.
func (s *pushConstantState) set(offset uint32, data []byte) {
	word := int(offset / 4)
	for i := 0; i+4 <= len(data) && word < len(s.data); i, word = i+4, word+1 {
		s.data[word] = binary.LittleEndian.Uint32(data[i:])
	}
	s.dirty = true
}

// pending returns the words root holds when they need writing, or nil.
func (s *pushConstantState) pending(root pushConstantRoot) []uint32 {
	if !s.dirty || root.words == 0 || int(root.words) > len(s.data) {
		return nil
	}
	s.dirty = false
	return s.data[:root.words]
}

// SetPushConstants stores push constants until the next draw writes them.
func (e *RenderPassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, offset uint32, data []byte) {
	if e.encoder == nil || !e.encoder.isRecording {
		return
	}
	e.pushConstants.set(offset, data)
}

// SetPushConstants stores push constants until the next dispatch writes them.
func (e *ComputePassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, offset uint32, data []byte) {
	if e.encoder == nil || !e.encoder.isRecording {
		return
	}
	e.pushConstants.set(offset, data)
}

// flushPushConstants writes the render pass's push constants into the
// pipeline's root constants when they changed or the root signature was set.
func (e *RenderPassEncoder) flushPushConstants() {
	root := e.pipeline.pushConstants
	if words := e.pushConstants.pending(root); words != nil {
		e.encoder.cmdList.SetGraphicsRoot32BitConstants(uint32(root.index), root.words, &words[0], 0)
	}
}

// flushPushConstants is the compute pass's flushPushConstants.
func (e *ComputePassEncoder) flushPushConstants() {
	root := e.pipeline.pushConstants
	if words := e.pushConstants.pending(root); words != nil {
		e.encoder.cmdList.SetComputeRoot32BitConstants(uint32(root.index), root.words, &words[0], 0)
	}
}
