// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"slices"
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/shaderir"
	"github.com/trogonengine/shader/backend"
	"github.com/trogonengine/shader/dxil"
	"github.com/trogonengine/shader/hlsl"
	"github.com/trogonengine/shader/ir"
)

func TestPushConstantWords(t *testing.T) {
	for _, c := range []struct {
		ranges []hal.PushConstantRange
		want   uint32
	}{
		{nil, 0},
		{[]hal.PushConstantRange{{Stages: gputypes.ShaderStageVertex, Range: hal.Range{Start: 0, End: 16}}}, 4},
		// naga reads from word 0, so the root constants start there.
		{[]hal.PushConstantRange{{Stages: gputypes.ShaderStageVertex, Range: hal.Range{Start: 16, End: 32}}}, 8},
		{[]hal.PushConstantRange{
			{Stages: gputypes.ShaderStageVertex, Range: hal.Range{Start: 0, End: 8}},
			{Stages: gputypes.ShaderStageFragment, Range: hal.Range{Start: 8, End: 128}},
		}, 32},
	} {
		if got := pushConstantWords(c.ranges); got != c.want {
			t.Errorf("pushConstantWords(%v) = %d, want %d", c.ranges, got, c.want)
		}
	}
}

func TestPushConstantState(t *testing.T) {
	var s pushConstantState
	root := pushConstantRoot{index: 3, words: 3}
	if s.pending(root) != nil {
		t.Fatal("pending before any upload")
	}
	s.set(4, []byte{1, 0, 0, 0, 2, 0, 0, 0})
	if got := s.pending(root); !slices.Equal(got, []uint32{0, 1, 2}) {
		t.Fatalf("pending = %v, want [0 1 2]", got)
	}
	if s.pending(root) != nil {
		t.Fatal("pending twice without a change")
	}
	// A new root signature drops the root arguments: they are written again.
	s.dirty = true
	if got := s.pending(root); len(got) != 3 {
		t.Fatalf("pending after a root signature change = %v", got)
	}
	s.dirty = true
	if s.pending(pushConstantRoot{}) != nil {
		t.Fatal("pending for a layout without push constants")
	}
}

// TestImmediatesTarget checks that both shader compilers read var<immediate>
// from the root constants register the layout gives them.
func TestImmediatesTarget(t *testing.T) {
	module, err := shaderir.Lower(`
struct PC { scale: f32 }
var<immediate> pc: PC;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1)
fn main() { out[0] = pc.scale; }
`)
	if err != nil {
		t.Fatalf("Lower: %v", err)
	}
	ep := &backend.EntryPointSelector{Stage: ir.StageCompute, Name: "main"}
	opts := hlsl.Options{
		ShaderModel: backend.ShaderModel{Major: 5, Minor: 1},
		BindingMap: map[ir.ResourceBinding]hlsl.BindTarget{
			{Group: 0, Binding: 0}: {Space: 0, Register: 0},
		},
		SpecialConstantsBinding: &hlsl.BindTarget{Register: 0},
		ImmediatesTarget:        &hlsl.BindTarget{Register: 1},
		EntryPoint:              ep,
	}
	source, _, err := hlsl.Compile(module.IR, opts)
	if err != nil {
		t.Fatalf("hlsl.Compile: %v", err)
	}
	if !strings.Contains(source, "register(b1)") {
		t.Errorf("HLSL has no constant buffer at b1:\n%s", source)
	}

	dopts := (&Device{}).dxilOptions()
	dopts.EntryPoint = ep
	dopts.BindingMap = hlslToDXILBindingMap(opts.BindingMap)
	dopts.SpecialConstantsBinding = &dxil.BindTarget{Register: 0}
	dopts.ImmediatesTarget = &dxil.BindTarget{Register: 1}
	if _, _, err := dxil.Compile(module.IR, dopts); err != nil {
		t.Errorf("dxil.Compile: %v", err)
	}
}
