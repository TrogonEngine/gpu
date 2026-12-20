// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"fmt"
	"slices"

	"github.com/trogonengine/gpu/internal/hal"
)

// Debug groups and markers are the encoders' pushDebugGroup:, popDebugGroup
// and insertDebugSignpost: (and the command buffer's push and pop between
// passes), shown by Xcode's GPU frame capture.
//
// Occlusion queries use the render pass's visibility result buffer. Metal
// adds to the visibility results instead of replacing them, so a pass writes
// into its query set's scratch buffer, zeroed ahead of the pass, and End
// copies the results of the queries it began into the set's results. The
// other queries of the set keep the results of earlier passes until they are
// resolved, as WebGPU asks.

// Visibility result modes (MTLVisibilityResultMode).
const (
	mtlVisibilityResultModeDisabled = 0
	mtlVisibilityResultModeBoolean  = 1
)

// occlusionResultSize is the size of one visibility result.
const occlusionResultSize = 8

// QuerySet implements hal.QuerySet for Metal: occlusion queries only.
// Timestamps need counter sample buffers, which this backend does not create
// (Device.CreateQuerySet returns hal.ErrTimestampsNotSupported for them).
type QuerySet struct {
	// results holds one uint64 per query, read by ResolveQuerySet.
	results ID
	// scratch is the visibility result buffer of the passes that use the
	// set; End copies from it into results.
	scratch ID
	count   uint32
}

// Destroy releases the set's buffers.
func (q *QuerySet) Destroy() {
	if q == nil {
		return
	}
	if q.results != 0 {
		Release(q.results)
		q.results = 0
	}
	if q.scratch != 0 {
		Release(q.scratch)
		q.scratch = 0
	}
}

// CreateQuerySet creates an occlusion query set.
func (d *Device) CreateQuerySet(desc *hal.QuerySetDescriptor) (hal.QuerySet, error) {
	if desc == nil {
		return nil, fmt.Errorf("metal: query set descriptor is nil")
	}
	if desc.Type != hal.QueryTypeOcclusion {
		return nil, hal.ErrTimestampsNotSupported
	}
	if desc.Count == 0 {
		return nil, fmt.Errorf("metal: query set count is 0")
	}
	pool := NewAutoreleasePool()
	defer pool.Drain()
	size := uintptr(desc.Count) * occlusionResultSize
	qs := &QuerySet{count: desc.Count}
	qs.results = MsgSend(d.raw, Sel("newBufferWithLength:options:"), size, uintptr(MTLResourceStorageModePrivate))
	qs.scratch = MsgSend(d.raw, Sel("newBufferWithLength:options:"), size, uintptr(MTLResourceStorageModePrivate))
	if qs.results == 0 || qs.scratch == 0 {
		qs.Destroy()
		return nil, fmt.Errorf("metal: failed to create occlusion query buffers")
	}
	if desc.Label != "" {
		label := NSString(desc.Label)
		_ = MsgSend(qs.results, Sel("setLabel:"), uintptr(label))
		Release(label)
	}
	return qs, nil
}

// DestroyQuerySet destroys a query set.
func (d *Device) DestroyQuerySet(qs hal.QuerySet) {
	if q, ok := qs.(*QuerySet); ok {
		q.Destroy()
	}
}

// resolveQuerySet copies count results from first on into dst at offset.
func (e *CommandEncoder) resolveQuerySet(set hal.QuerySet, first, count uint32, dst hal.Buffer, offset uint64) {
	qs, ok := set.(*QuerySet)
	buf, okBuf := dst.(*Buffer)
	if e.cmdBuffer == 0 || !ok || qs == nil || qs.results == 0 || !okBuf || buf == nil || count == 0 {
		return
	}
	pool := NewAutoreleasePool()
	defer pool.Drain()
	blit := MsgSend(e.cmdBuffer, Sel("blitCommandEncoder"))
	if blit == 0 {
		return
	}
	_ = MsgSend(blit, Sel("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
		uintptr(qs.results), uintptr(first)*occlusionResultSize, uintptr(buf.raw), uintptr(offset),
		uintptr(count)*occlusionResultSize)
	_ = MsgSend(blit, Sel("endEncoding"))
}

// passMarker is a debug group or marker of a pass whose native encoder does
// not exist yet (beginNative replays them).
type passMarker struct {
	op    uint8 // markerPush, markerPop or markerInsert
	label string
}

const (
	markerPush = iota
	markerPop
	markerInsert
)

// passDebugOcclusion is the debug and occlusion state of a render pass.
type passDebugOcclusion struct {
	// set is the pass's occlusion query set, nil when it has none.
	set *QuerySet
	// queries are the queries the pass began, copied into the set at End.
	queries []uint32
	// mode and offset are the visibility result mode to set when the native
	// encoder is created.
	mode, offset uintptr
	// markers wait for the native encoder.
	markers []passMarker
}

// beginOcclusion points the pass descriptor at the set's scratch buffer,
// zeroed first, and returns the set (nil when the pass has none).
func (e *CommandEncoder) beginOcclusion(rpDesc ID, set hal.QuerySet) *QuerySet {
	qs, ok := set.(*QuerySet)
	if !ok || qs == nil || qs.scratch == 0 {
		return nil
	}
	blit := MsgSend(e.cmdBuffer, Sel("blitCommandEncoder"))
	if blit == 0 {
		e.failRecording(fmt.Errorf("metal: failed to create blit encoder for occlusion queries"))
		return nil
	}
	_ = MsgSend(blit, Sel("fillBuffer:range:value:"), uintptr(qs.scratch), 0,
		uintptr(qs.count)*occlusionResultSize, 0)
	_ = MsgSend(blit, Sel("endEncoding"))
	_ = MsgSend(rpDesc, Sel("setVisibilityResultBuffer:"), uintptr(qs.scratch))
	return qs
}

// endOcclusion copies the results of the queries the pass began from the
// scratch buffer into the set, after the pass's encoder ended.
func (e *RenderPassEncoder) endOcclusion() {
	o := &e.debugOcclusion
	qs := o.set
	o.set = nil
	if qs == nil || len(o.queries) == 0 || e.commandEncoder == nil || e.commandEncoder.cmdBuffer == 0 {
		return
	}
	pool := NewAutoreleasePool()
	defer pool.Drain()
	blit := MsgSend(e.commandEncoder.cmdBuffer, Sel("blitCommandEncoder"))
	if blit == 0 {
		e.commandEncoder.failRecording(fmt.Errorf("metal: failed to create blit encoder for occlusion queries"))
		return
	}
	slices.Sort(o.queries)
	first, count := o.queries[0], uint32(1)
	flush := func() {
		at := uintptr(first) * occlusionResultSize
		_ = MsgSend(blit, Sel("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
			uintptr(qs.scratch), at, uintptr(qs.results), at, uintptr(count)*occlusionResultSize)
	}
	for _, q := range o.queries[1:] {
		if q == first+count {
			count++
			continue
		}
		flush()
		first, count = q, 1
	}
	flush()
	_ = MsgSend(blit, Sel("endEncoding"))
	o.queries = o.queries[:0]
}

// setVisibility sets the visibility result mode, at once or when the native
// encoder is created.
func (e *RenderPassEncoder) setVisibility(mode, offset uintptr) {
	e.debugOcclusion.mode, e.debugOcclusion.offset = mode, offset
	if e.raw != 0 {
		_ = MsgSend(e.raw, Sel("setVisibilityResultMode:offset:"), mode, offset)
	}
}

// replayDebugOcclusion applies what came before the native encoder.
func (e *RenderPassEncoder) replayDebugOcclusion() {
	o := &e.debugOcclusion
	for _, m := range o.markers {
		e.sendMarker(m.op, m.label)
	}
	o.markers = o.markers[:0]
	if o.mode != mtlVisibilityResultModeDisabled {
		_ = MsgSend(e.raw, Sel("setVisibilityResultMode:offset:"), o.mode, o.offset)
	}
}

// BeginOcclusionQuery begins query index of the pass's set.
func (e *RenderPassEncoder) BeginOcclusionQuery(index uint32) {
	qs := e.debugOcclusion.set
	if qs == nil || index >= qs.count {
		return
	}
	e.debugOcclusion.queries = append(e.debugOcclusion.queries, index)
	e.setVisibility(mtlVisibilityResultModeBoolean, uintptr(index)*occlusionResultSize)
}

// EndOcclusionQuery ends the pass's active occlusion query.
func (e *RenderPassEncoder) EndOcclusionQuery(uint32) {
	if e.debugOcclusion.set != nil {
		e.setVisibility(mtlVisibilityResultModeDisabled, 0)
	}
}

// sendMarker sends a debug group or marker to an encoder or command buffer.
func sendMarker(target ID, op uint8, label string) {
	if target == 0 {
		return
	}
	if op == markerPop {
		_ = MsgSend(target, Sel("popDebugGroup"))
		return
	}
	pool := NewAutoreleasePool()
	defer pool.Drain()
	str := NSString(label)
	if op == markerPush {
		_ = MsgSend(target, Sel("pushDebugGroup:"), uintptr(str))
	} else {
		_ = MsgSend(target, Sel("insertDebugSignpost:"), uintptr(str))
	}
	Release(str)
}

func (e *RenderPassEncoder) sendMarker(op uint8, label string) {
	if e.raw == 0 {
		e.debugOcclusion.markers = append(e.debugOcclusion.markers, passMarker{op: op, label: label})
		return
	}
	sendMarker(e.raw, op, label)
}

// BeginDebugMarker opens a debug group in the pass.
func (e *RenderPassEncoder) BeginDebugMarker(label string) { e.sendMarker(markerPush, label) }

// EndDebugMarker closes the debug group opened last in the pass.
func (e *RenderPassEncoder) EndDebugMarker() { e.sendMarker(markerPop, "") }

// InsertDebugMarker inserts a signpost in the pass.
func (e *RenderPassEncoder) InsertDebugMarker(label string) { e.sendMarker(markerInsert, label) }

// BeginDebugMarker opens a debug group in the pass.
func (e *ComputePassEncoder) BeginDebugMarker(label string) { sendMarker(e.raw, markerPush, label) }

// EndDebugMarker closes the debug group opened last in the pass.
func (e *ComputePassEncoder) EndDebugMarker() { sendMarker(e.raw, markerPop, "") }

// InsertDebugMarker inserts a signpost in the pass.
func (e *ComputePassEncoder) InsertDebugMarker(label string) {
	sendMarker(e.raw, markerInsert, label)
}

// BeginDebugMarker opens a debug group on the command buffer, around the
// passes and copies that follow.
func (e *CommandEncoder) BeginDebugMarker(label string) { sendMarker(e.cmdBuffer, markerPush, label) }

// EndDebugMarker closes the command buffer's debug group opened last.
func (e *CommandEncoder) EndDebugMarker() { sendMarker(e.cmdBuffer, markerPop, "") }

// InsertDebugMarker marks the command buffer with an empty debug group
// named label: a command buffer has no signposts, and outside a pass this
// encoder keeps no encoder open to put one in.
func (e *CommandEncoder) InsertDebugMarker(label string) {
	sendMarker(e.cmdBuffer, markerPush, label)
	sendMarker(e.cmdBuffer, markerPop, "")
}
