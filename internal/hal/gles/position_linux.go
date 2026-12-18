// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build linux && !(js && wasm)

package gles

import (
	"regexp"
	"strings"
)

var positionToken = regexp.MustCompile(`\bgl_Position\b`)

// On NVIDIA GL (observed on RTX 3070 Ti), a cold compilation with an early
// return setting w=1 can omit perspective division on another path with
// varying w. Have GLSL copy the final position out once, including the
// coordinate conversion on each path. Keep invariant declarations global.
// Reproduce with __GL_SHADER_DISK_CACHE=0 and TestPerspectiveInterpolation/gles.
func mergePositionWrites(src string) string {
	const main = "void main() {"
	header, body, ok := strings.Cut(src, main)
	if !ok || strings.Count(body, "gl_Position =") < 2 {
		return src
	}
	// Generated names can also occur in user-provided WGSL.
	name := "_trogon_vertex"
	for strings.Contains(src, name) {
		name += "x"
	}
	pos := name + "_position"
	return header + "void " + name + "(out vec4 " + pos + ") {" +
		positionToken.ReplaceAllString(body, pos) +
		"\nvoid main() { " + name + "(gl_Position); }\n"
}
