// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build linux && !android && !(js && wasm)

package gl

import (
	"fmt"
	"testing"
	"unsafe"

	"runtime/native"
)

// growStack makes the goroutine stack grow, and so move, below its caller.
func growStack(n int) byte {
	var frame [1024]byte
	frame[n%len(frame)] = byte(n)
	if n > 0 {
		frame[0] += growStack(n - 1)
	}
	return frame[n%len(frame)]
}

// Arguments that stay on the stack reach the C function unchanged, integers
// and floats, also when the stack moves during the call.
func TestCallNumbersPassesArguments(t *testing.T) {
	// This fixture constructs Context without going through the GL loader.
	if err := initCommonCallInterfaces(); err != nil {
		t.Fatal(err)
	}
	var got string
	callback := func(fn any) unsafe.Pointer {
		p := native.NewCallback(fn)
		return *(*unsafe.Pointer)(unsafe.Pointer(&p))
	}
	c := &Context{
		glDrawElementsInstancedBaseVertexBaseInstance: callback(func(mode uint32, count int32, typ uint32, indices uintptr, instances, base int32, first uint32) {
			growStack(200)
			got = fmt.Sprint(mode, count, typ, indices, instances, base, first)
		}),
		glBlendColor: callback(func(r, g, b, a float32) {
			growStack(200)
			got = fmt.Sprint(r, g, b, a)
		}),
		glBindBufferRange: callback(func(target, index, buffer uint32, offset, size uintptr) {
			growStack(200)
			got = fmt.Sprint(target, index, buffer, offset, size)
		}),
	}
	const offset = ^uintptr(0) - 7 // needs every bit of a pointer
	for _, tt := range []struct {
		name string
		call func()
		want string
	}{
		{"draw", func() { c.DrawElementsInstancedBaseVertexBaseInstance(4, 36, UNSIGNED_INT, offset, 2, -7, 9) }, fmt.Sprint("4 36 5125 ", offset, " 2 -7 9")},
		{"floats", func() { c.BlendColor(0.25, 0.5, -1, 2) }, "0.25 0.5 -1 2"},
		{"range", func() { c.BindBufferRange(UNIFORM_BUFFER, 3, 8, 256, 64) }, "35345 3 8 256 64"},
	} {
		// A new goroutine starts with a small stack, so growStack moves it.
		done := make(chan struct{})
		go func() { defer close(done); tt.call() }()
		<-done
		if got != tt.want {
			t.Errorf("%s: C received %s, want %s", tt.name, got, tt.want)
		}
	}
}
