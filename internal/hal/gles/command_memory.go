// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import "slices"

// Slab chunks double from slabFirstChunk to slabMaxChunk elements, so a small
// recording takes little memory. A recording that is reused keeps at most
// slabKeptChunks of them per kind (about 33,000 elements) and maxKeptCommands
// entries of the command list: one huge frame must not hold its memory for
// good.
const (
	slabFirstChunk  = 8
	slabMaxChunk    = 1024
	slabKeptChunks  = 40
	maxKeptCommands = 1 << 17
)

// slab stores values of one type in chunks that never move, so a pointer to a
// value stays valid until reset.
type slab[T any] struct {
	chunks [][]T // chunks[:cur] are done, chunks[cur] fills up, the rest is empty
	cur    int
}

// add stores v and returns its place.
func (s *slab[T]) add(v T) *T {
	c := s.room(1)
	*c = append(*c, v)
	return &(*c)[len(*c)-1]
}

// addSlice stores a copy of v, or returns nil when v is empty.
func (s *slab[T]) addSlice(v []T) []T {
	if len(v) == 0 {
		return nil
	}
	if len(v) > slabMaxChunk {
		return slices.Clone(v)
	}
	c := s.room(len(v))
	start := len(*c)
	*c = append(*c, v...)
	return slices.Clip((*c)[start:])
}

// room returns the chunk that takes the next n elements without growing.
func (s *slab[T]) room(n int) *[]T {
	for s.cur < len(s.chunks) {
		if c := &s.chunks[s.cur]; cap(*c)-len(*c) >= n {
			return c
		}
		s.cur++
	}
	size := slabMaxChunk
	if shift := len(s.chunks); shift < 7 {
		size = slabFirstChunk << shift
	}
	s.chunks = append(s.chunks, make([]T, 0, max(size, n)))
	return &s.chunks[s.cur]
}

// reset forgets every value and keeps the chunks for the next recording. The
// values are cleared so they keep no buffer, texture or bind group alive.
func (s *slab[T]) reset() {
	for i := range s.chunks[:min(s.cur+1, len(s.chunks))] {
		clear(s.chunks[i])
		s.chunks[i] = s.chunks[i][:0]
	}
	if len(s.chunks) > slabKeptChunks {
		clear(s.chunks[slabKeptChunks:])
		s.chunks = s.chunks[:slabKeptChunks]
	}
	s.cur = 0
}

// commandMemory holds the commands of one recording: the command list and a
// slab for each kind that is recorded per draw, dispatch or copy. Without it
// every command was a heap object of its own, thousands a frame. Commands
// recorded a few times per pass are still allocated one by one.
//
// It has one owner at a time: the encoder while it records, then the command
// buffer EndEncoding returns, then again an encoder once ResetAll is told that
// nothing can execute the command buffer anymore. A command buffer that never
// comes back, because it was dropped or freed, leaves its memory to the
// garbage collector.
type commandMemory struct {
	list []Command

	barriers            slab[MemoryBarrierCommand]
	copyBuffers         slab[CopyBufferCommand]
	programs            slab[UseProgramCommand]
	pipelineStates      slab[SetPipelineStateCommand]
	bindGroups          slab[SetBindGroupCommand]
	bindSamplers        slab[BindSamplerCommand]
	vertexBuffers       slab[SetVertexBufferCommand]
	disableAttribs      slab[DisableVertexAttribsCommand]
	indexBuffers        slab[SetIndexBufferCommand]
	viewports           slab[SetViewportCommand]
	scissors            slab[SetScissorCommand]
	blendConstants      slab[SetBlendConstantCommand]
	stencilRefs         slab[SetStencilRefCommand]
	draws               slab[DrawCommand]
	indexedDraws        slab[DrawIndexedCommand]
	indirectDraws       slab[DrawIndirectCommand]
	indexedIndirect     slab[DrawIndexedIndirectCommand]
	dispatches          slab[DispatchCommand]
	indirectDispatches  slab[DispatchIndirectCommand]
	beginQueries        slab[BeginQueryCommand]
	endQueries          slab[EndQueryCommand]
	offsetsAndLocations slab[uint32] // dynamic offsets and vertex attribute locations
}

// reset empties m for the next recording. commands is the list that was
// recorded into it.
func (m *commandMemory) reset(commands []Command) {
	clear(commands)
	m.list = nil
	if cap(commands) <= maxKeptCommands {
		m.list = commands[:0]
	}
	m.barriers.reset()
	m.copyBuffers.reset()
	m.programs.reset()
	m.pipelineStates.reset()
	m.bindGroups.reset()
	m.bindSamplers.reset()
	m.vertexBuffers.reset()
	m.disableAttribs.reset()
	m.indexBuffers.reset()
	m.viewports.reset()
	m.scissors.reset()
	m.blendConstants.reset()
	m.stencilRefs.reset()
	m.draws.reset()
	m.indexedDraws.reset()
	m.indirectDraws.reset()
	m.indexedIndirect.reset()
	m.dispatches.reset()
	m.indirectDispatches.reset()
	m.beginQueries.reset()
	m.endQueries.reset()
	m.offsetsAndLocations.reset()
}

// memory returns the memory of the current recording.
func (e *CommandEncoder) memory() *commandMemory {
	if e.mem == nil {
		e.mem = &commandMemory{}
	}
	return e.mem
}

// dropRecording empties the encoder's recording and keeps its memory.
func (e *CommandEncoder) dropRecording() {
	if e.mem != nil && e.commands != nil {
		e.mem.reset(e.commands)
	}
	e.commands = nil
}

// record appends cmd to the encoder's commands, stored in s, a slab of the
// encoder's memory.
func record[T any, P interface {
	*T
	Command
}](e *CommandEncoder, s *slab[T], cmd T) {
	e.commands = append(e.commands, P(s.add(cmd)))
}
