// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build linux && !(js && wasm)

package gles

import (
	"strings"
	"testing"
)

func TestMergePositionWrites(t *testing.T) {
	const header = "invariant gl_Position;\nfloat _trogon_vertex;\n"
	const single = header + "void main() { gl_Position = vec4(1.0); }"
	if mergePositionWrites(single) != single {
		t.Fatal("single-output shader changed")
	}
	const src = header + `void main() {
    if (a) { gl_Position = vec4(1.0); return; }
    gl_Position = vec4(my_gl_Position, 1.0);
    gl_Position.yz = vec2(-gl_Position.y, gl_Position.z * 2.0 - gl_Position.w);
}`
	got := mergePositionWrites(src)
	if !strings.HasPrefix(got, header+"void _trogon_vertexx(out vec4 _trogon_vertexx_position)") ||
		!strings.HasSuffix(got, "void main() { _trogon_vertexx(gl_Position); }\n") ||
		!strings.Contains(got, "vec4(my_gl_Position, 1.0)") ||
		strings.Count(got, "_trogon_vertexx_position") != 7 ||
		strings.Count(got, "gl_Position") != 3 {
		t.Fatalf("unexpected vertex source:\n%s", got)
	}
}
