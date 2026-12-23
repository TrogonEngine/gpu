// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"github.com/trogonengine/gpu/internal/hal/gles/gl"
)

// Debug groups and markers are KHR_debug groups and messages
// (glPushDebugGroup, glPopDebugGroup, glDebugMessageInsert), shown by
// RenderDoc and apitrace; a context without them (before GL 4.3 or ES 3.2,
// and without GL_KHR_debug) skips them. Occlusion queries are
// GL_ANY_SAMPLES_PASSED queries (Device.CreateQuerySet), whose result
// ResolveQuerySet writes as 1 when any sample passed, else 0. GL queries need
// no reset: glBeginQuery starts a new result.

// maxDebugMessageBytes is under GL_MAX_DEBUG_MESSAGE_LENGTH, which is at least
// 1024 including the terminator; a longer label is cut.
const maxDebugMessageBytes = 1023

func clipDebugMessage(label string) string {
	if len(label) > maxDebugMessageBytes {
		return label[:maxDebugMessageBytes]
	}
	return label
}

// PushDebugGroupCommand opens a debug group (glPushDebugGroup).
type PushDebugGroupCommand struct {
	label string
}

// Execute implements Command.
func (c *PushDebugGroupCommand) Execute(ctx *gl.Context) {
	ctx.PushDebugGroup(gl.DEBUG_SOURCE_APPLICATION, 0, c.label)
}

// PopDebugGroupCommand closes the debug group opened last (glPopDebugGroup).
type PopDebugGroupCommand struct{}

// Execute implements Command.
func (c *PopDebugGroupCommand) Execute(ctx *gl.Context) {
	ctx.PopDebugGroup()
}

// InsertDebugMarkerCommand inserts a debug marker (glDebugMessageInsert).
type InsertDebugMarkerCommand struct {
	label string
}

// Execute implements Command.
func (c *InsertDebugMarkerCommand) Execute(ctx *gl.Context) {
	ctx.DebugMessageInsert(gl.DEBUG_SOURCE_APPLICATION, gl.DEBUG_TYPE_MARKER, 0,
		gl.DEBUG_SEVERITY_NOTIFICATION, c.label)
}

// BeginQueryCommand starts a query (glBeginQuery).
type BeginQueryCommand struct {
	target uint32
	query  uint32
}

// Execute implements Command.
func (c *BeginQueryCommand) Execute(ctx *gl.Context) {
	ctx.BeginQuery(c.target, c.query)
}

// EndQueryCommand ends the active query of target (glEndQuery).
type EndQueryCommand struct {
	target uint32
}

// Execute implements Command.
func (c *EndQueryCommand) Execute(ctx *gl.Context) {
	ctx.EndQuery(c.target)
}

// BeginDebugMarker records a debug group start.
func (e *CommandEncoder) BeginDebugMarker(label string) {
	e.commands = append(e.commands, &PushDebugGroupCommand{label: clipDebugMessage(label)})
}

// EndDebugMarker records the end of the debug group opened last.
func (e *CommandEncoder) EndDebugMarker() {
	e.commands = append(e.commands, &PopDebugGroupCommand{})
}

// InsertDebugMarker records a debug marker.
func (e *CommandEncoder) InsertDebugMarker(label string) {
	e.commands = append(e.commands, &InsertDebugMarkerCommand{label: clipDebugMessage(label)})
}

// BeginDebugMarker records a debug group start in the pass.
func (e *RenderPassEncoder) BeginDebugMarker(label string) { e.encoder.BeginDebugMarker(label) }

// EndDebugMarker records the end of the debug group opened last.
func (e *RenderPassEncoder) EndDebugMarker() { e.encoder.EndDebugMarker() }

// InsertDebugMarker records a debug marker in the pass.
func (e *RenderPassEncoder) InsertDebugMarker(label string) { e.encoder.InsertDebugMarker(label) }

// BeginDebugMarker records a debug group start in the pass.
func (e *ComputePassEncoder) BeginDebugMarker(label string) { e.encoder.BeginDebugMarker(label) }

// EndDebugMarker records the end of the debug group opened last.
func (e *ComputePassEncoder) EndDebugMarker() { e.encoder.EndDebugMarker() }

// InsertDebugMarker records a debug marker in the pass.
func (e *ComputePassEncoder) InsertDebugMarker(label string) { e.encoder.InsertDebugMarker(label) }

// occlusionSet returns the pass's occlusion query set, nil when it has none.
func (e *RenderPassEncoder) occlusionSet() *QuerySet {
	if e.desc == nil {
		return nil
	}
	qs, ok := e.desc.OcclusionQuerySet.(*QuerySet)
	if !ok || qs == nil || qs.target != gl.ANY_SAMPLES_PASSED {
		return nil
	}
	return qs
}

// BeginOcclusionQuery records the start of query index of the pass's set.
func (e *RenderPassEncoder) BeginOcclusionQuery(index uint32) {
	qs := e.occlusionSet()
	if qs == nil || int(index) >= len(qs.queries) {
		return
	}
	record(e.encoder, &e.encoder.memory().beginQueries, BeginQueryCommand{target: qs.target, query: qs.queries[index]})
}

// EndOcclusionQuery records the end of the pass's active occlusion query.
func (e *RenderPassEncoder) EndOcclusionQuery(uint32) {
	qs := e.occlusionSet()
	if qs == nil {
		return
	}
	record(e.encoder, &e.encoder.memory().endQueries, EndQueryCommand{target: qs.target})
}
