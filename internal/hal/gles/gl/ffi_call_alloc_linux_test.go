// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

// Not under -race: there sync.Pool drops items at random, so Trogon Native's own pool
// of call frames allocates.

//go:build linux && !race && !(js && wasm)

package gl

import (
	"testing"

	"runtime/native"
)

// The calls recorded per draw make no heap object. abs stands in for the GL
// functions: it ignores every argument but the first.
func TestCallNumbersDoesNotAllocate(t *testing.T) {
	// This fixture constructs Context without going through the GL loader.
	if err := initCommonCallInterfaces(); err != nil {
		t.Fatal(err)
	}
	lib, err := native.LoadLibrary("libc.so.6")
	if err != nil {
		t.Skip(err)
	}
	abs, err := native.GetSymbol(lib, "abs")
	if err != nil {
		t.Skip(err)
	}
	c := &Context{
		glDrawElementsInstancedBaseVertexBaseInstance: abs, glBindBufferRange: abs, glBlendColor: abs,
		glEnable: abs, glVertexAttribPointer: abs,
	}
	if n := testing.AllocsPerRun(100, func() {
		c.DrawElementsInstancedBaseVertexBaseInstance(4, 36, UNSIGNED_INT, 64, 2, -7, 9)
		c.BindBufferRange(UNIFORM_BUFFER, 3, 8, 256, 64)
		c.BlendColor(0.25, 0.5, -1, 2)
		c.Enable(BLEND)
		c.VertexAttribPointer(1, 3, FLOAT, true, 12, 8)
	}); n != 0 {
		t.Errorf("%v allocations, want 0", n)
	}
}
