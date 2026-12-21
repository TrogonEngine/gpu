// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package mslmap_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/shader/ir"
	"github.com/trogonengine/shader/msl"
)

const wgslImmediates = `
struct PC { scale: u32 }
var<immediate> pc: PC;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn main() {
    out[0] = pc.scale * arrayLength(&out);
}
`

// TestStageLayoutReservesImmediates checks that the push constants take the
// buffer slot after the bindings and the sizes argument.
func TestStageLayoutReservesImmediates(t *testing.T) {
	t.Parallel()

	module := lower(t, wgslImmediates)
	layout := stageLayout(t, gputypes.ShaderStageCompute, []gputypes.BindGroupLayoutEntry{
		bufferEntry(0, gputypes.ShaderStageCompute, gputypes.BufferBindingTypeStorage),
	})
	if layout.ImmediatesSlot != -1 {
		t.Fatalf("ImmediatesSlot = %d before ReserveImmediates, want -1", layout.ImmediatesSlot)
	}
	if err := layout.ReserveImmediates(); err != nil {
		t.Fatalf("ReserveImmediates: %v", err)
	}
	if layout.SizesSlot != 1 || layout.ImmediatesSlot != 2 {
		t.Fatalf("SizesSlot, ImmediatesSlot = %d, %d, want 1, 2", layout.SizesSlot, layout.ImmediatesSlot)
	}
	source, _, err := msl.Compile(module, layout.Options(ir.StageCompute, "main"))
	if err != nil {
		t.Fatalf("msl.Compile: %v", err)
	}
	want := map[string]string{"out": "0", "_buffer_sizes": "1", "pc": "2"}
	for name, slot := range want {
		if got := bufferSlots(source)[name]; got != slot {
			t.Errorf("%s at [[buffer(%s)]], want %s\n%s", name, got, slot, source)
		}
	}
}
