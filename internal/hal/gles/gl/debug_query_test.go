//go:build (linux || windows) && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package gl

import "testing"

// A context whose driver exports none of the occlusion and debug group
// functions reports them missing and skips their calls.
func TestOcclusionAndDebugGroupsMissing(t *testing.T) {
	c := &Context{}
	if err := c.Load(noProcs); err == nil {
		t.Fatal("Load of a driver exporting nothing succeeded")
	}
	if c.SupportsOcclusionQueries() {
		t.Error("SupportsOcclusionQueries() = true without glBeginQuery")
	}
	if c.SupportsDebugGroups() {
		t.Error("SupportsDebugGroups() = true without glPushDebugGroup")
	}
	c.BeginQuery(ANY_SAMPLES_PASSED, 1)
	c.EndQuery(ANY_SAMPLES_PASSED)
	c.PushDebugGroup(DEBUG_SOURCE_APPLICATION, 0, "group")
	c.PopDebugGroup()
	c.DebugMessageInsert(DEBUG_SOURCE_APPLICATION, DEBUG_TYPE_MARKER, 0, DEBUG_SEVERITY_NOTIFICATION, "")
	if got := c.QueryResult(1); got != 0 {
		t.Errorf("QueryResult() = %d without the query functions, want 0", got)
	}
}

// An empty debug message still points at memory, with a length of 0.
func TestDebugMessage(t *testing.T) {
	if p, n := debugMessage(""); p == nil || n != 0 {
		t.Fatalf("debugMessage(\"\") = (%v, %d), want a pointer and 0", p, n)
	}
	if p, n := debugMessage("abc"); p == nil || n != 3 {
		t.Fatalf("debugMessage(\"abc\") = (%v, %d), want a pointer and 3", p, n)
	}
}
