// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"strings"
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/shader/glsl"
	"github.com/trogonengine/shader/ir"
)

const glslWorkgroupShader = `
var<workgroup> wg: array<u32, 64>;
@group(0) @binding(0) var<storage, read_write> out: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {
    out[i] = wg[i];
}
`

// TestCompileWGSLToGLSLWorkgroupZeroInit checks that a compute stage zeroes
// its workgroup memory unless it opted out (ZeroInitializeWorkgroupMemory
// false): GL leaves shared memory undefined, so the zero stores are
// naga's.
func TestCompileWGSLToGLSLWorkgroupZeroInit(t *testing.T) {
	sm, err := newShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: glslWorkgroupShader}}, nil)
	if err != nil {
		t.Fatalf("newShaderModule: %v", err)
	}
	compile := func(on bool) string {
		t.Helper()
		src, _, err := compileWGSLToGLSL(glsl.Version430, false, sm, ir.StageCompute, "main", nil, nil, workgroupZeroInit(on))
		if err != nil {
			t.Fatalf("compileWGSLToGLSL(zero init %v): %v", on, err)
		}
		return src
	}
	on, off := compile(true), compile(false)
	if on == off {
		t.Fatal("the GLSL is the same with and without workgroup zeroing")
	}
	if strings.Count(on, "barrier()") <= strings.Count(off, "barrier()") {
		t.Errorf("zeroing GLSL has no extra barrier:\n%s", on)
	}
}
