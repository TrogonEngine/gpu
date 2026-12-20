// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (linux || windows) && !(js && wasm)

package gles

import (
	"strings"
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/gles/gl"
)

// Debug markers and occlusion queries become commands in the encoder's list,
// in order, whichever encoder records them.
func TestDebugMarkersAndOcclusionCommands(t *testing.T) {
	enc := &CommandEncoder{}
	set := &QuerySet{queries: []uint32{11, 12}, target: gl.ANY_SAMPLES_PASSED}
	pass := &RenderPassEncoder{encoder: enc, desc: &hal.RenderPassDescriptor{OcclusionQuerySet: set}}
	compute := &ComputePassEncoder{encoder: enc}
	long := strings.Repeat("x", maxDebugMessageBytes+5)

	enc.BeginDebugMarker("frame")
	pass.BeginDebugMarker("draws")
	pass.BeginOcclusionQuery(1)
	pass.EndOcclusionQuery(1)
	pass.BeginOcclusionQuery(2) // out of range: nothing
	pass.InsertDebugMarker(long)
	pass.EndDebugMarker()
	compute.BeginDebugMarker("dispatches")
	compute.InsertDebugMarker("d0")
	compute.EndDebugMarker()
	enc.InsertDebugMarker("done")
	enc.EndDebugMarker()

	want := []Command{
		&PushDebugGroupCommand{label: "frame"},
		&PushDebugGroupCommand{label: "draws"},
		&BeginQueryCommand{target: gl.ANY_SAMPLES_PASSED, query: 12},
		&EndQueryCommand{target: gl.ANY_SAMPLES_PASSED},
		&InsertDebugMarkerCommand{label: long[:maxDebugMessageBytes]},
		&PopDebugGroupCommand{},
		&PushDebugGroupCommand{label: "dispatches"},
		&InsertDebugMarkerCommand{label: "d0"},
		&PopDebugGroupCommand{},
		&InsertDebugMarkerCommand{label: "done"},
		&PopDebugGroupCommand{},
	}
	if len(enc.commands) != len(want) {
		t.Fatalf("recorded %d commands, want %d: %#v", len(enc.commands), len(want), enc.commands)
	}
	for i, w := range want {
		if !sameCommand(enc.commands[i], w) {
			t.Fatalf("command %d = %#v, want %#v", i, enc.commands[i], w)
		}
	}
	// A context without the functions skips them.
	ctx := &gl.Context{}
	for _, c := range enc.commands {
		c.Execute(ctx)
	}
}

func sameCommand(a, b Command) bool {
	switch a := a.(type) {
	case *PushDebugGroupCommand:
		b, ok := b.(*PushDebugGroupCommand)
		return ok && *a == *b
	case *PopDebugGroupCommand:
		_, ok := b.(*PopDebugGroupCommand)
		return ok
	case *InsertDebugMarkerCommand:
		b, ok := b.(*InsertDebugMarkerCommand)
		return ok && *a == *b
	case *BeginQueryCommand:
		b, ok := b.(*BeginQueryCommand)
		return ok && *a == *b
	case *EndQueryCommand:
		b, ok := b.(*EndQueryCommand)
		return ok && *a == *b
	}
	return false
}

// A pass without an occlusion query set, or with a timestamp set, records no
// query.
func TestOcclusionWithoutSet(t *testing.T) {
	for _, desc := range []*hal.RenderPassDescriptor{
		nil,
		{},
		{OcclusionQuerySet: &QuerySet{queries: []uint32{1}, target: gl.TIMESTAMP}},
	} {
		enc := &CommandEncoder{}
		pass := &RenderPassEncoder{encoder: enc, desc: desc}
		pass.BeginOcclusionQuery(0)
		pass.EndOcclusionQuery(0)
		if len(enc.commands) != 0 {
			t.Fatalf("desc %+v: recorded %d commands", desc, len(enc.commands))
		}
	}
}
