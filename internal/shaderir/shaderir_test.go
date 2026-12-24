// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package shaderir

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	naga "github.com/trogonengine/shader"
	"github.com/trogonengine/shader/backend"
	"github.com/trogonengine/shader/hlsl"
	"github.com/trogonengine/shader/ir"
	"github.com/trogonengine/shader/spirv"
)

const overrideShader = `
override wg: u32 = 4u;
@group(0) @binding(0) var<storage, read_write> out: array<u32, 16>;

@compute @workgroup_size(wg, 2)
fn main(@builtin(local_invocation_index) i: u32) {
    out[i] = i;
}

@compute @workgroup_size(1)
fn other() {
    out[0] = 1u;
}
`

const plainShader = `
@group(0) @binding(0) var<storage, read_write> out: array<u32, 16>;

@compute @workgroup_size(1)
fn main() {
    out[0] = 1u;
}
`

func TestPerStage(t *testing.T) {
	withOverrides, err := Lower(overrideShader)
	if err != nil {
		t.Fatal(err)
	}
	plain, err := Lower(plainShader)
	if err != nil {
		t.Fatal(err)
	}
	if !PerStage(withOverrides.IR, nil) {
		t.Error("PerStage(module with overrides, nil) = false")
	}
	if PerStage(plain.IR, nil) {
		t.Error("PerStage(module without overrides, nil) = true")
	}
	mesh := &ir.Module{EntryPoints: []ir.EntryPoint{{Stage: ir.StageFragment}, {Stage: ir.StageMesh}}}
	if !PerStage(mesh, nil) {
		t.Error("PerStage(module with a mesh stage, nil) = false: its stages must not share a module")
	}
	if !PerStage(plain.IR, map[string]float64{"x": 1}) {
		t.Error("PerStage(module without overrides, constants) = false: unknown keys must be rejected")
	}
}

func TestSpecialize(t *testing.T) {
	module, err := Lower(overrideShader)
	if err != nil {
		t.Fatal(err)
	}
	out, err := Specialize(module, ir.StageCompute, "main", map[string]float64{"wg": 3})
	if err != nil {
		t.Fatalf("Specialize: %v", err)
	}
	if len(out.IR.EntryPoints) != 1 || out.IR.EntryPoints[0].Name != "main" {
		t.Fatalf("entry points = %v, want only main", out.IR.EntryPoints)
	}
	if got := out.IR.EntryPoints[0].Workgroup; got != [3]uint32{3, 2, 1} {
		t.Errorf("workgroup size = %v, want [3 2 1]", got)
	}
	if _, err := SPIRV(out.IR, spirv.Options{Version: spirv.Version1_3}); err != nil {
		t.Errorf("SPIRV of the specialized module: %v", err)
	}

	_, err = Specialize(module, ir.StageCompute, "main", map[string]float64{"nope": 1})
	var pce *naga.PipelineConstantError
	if !errors.Is(err, naga.ErrOverrideNotFound) || !errors.As(err, &pce) || pce.Key != "nope" {
		t.Errorf("unknown constant: error %v, want a *naga.PipelineConstantError for key nope", err)
	}
	if err != nil && !strings.Contains(err.Error(), `compute entry point "main"`) {
		t.Errorf("error %q does not name the stage and entry point", err)
	}
	if _, err := Specialize(module, ir.StageVertex, "main", nil); !errors.Is(err, backend.ErrEntryPointNotFound) {
		t.Errorf("wrong stage: error %v, want backend.ErrEntryPointNotFound", err)
	}
}

// TestForEntryPoint compiles each entry point of a module to HLSL with only
// the bindings it uses in the map, as a pipeline layout has them. The whole
// module fails for both: naga's HLSL writer wants a binding for every global.
func TestForEntryPoint(t *testing.T) {
	module, err := Lower(`
@group(0) @binding(0) var<storage, read_write> data: array<u32, 4>;
@group(0) @binding(1) var<storage, read> unused: array<u32, 4>;

@compute @workgroup_size(1)
fn cs_main() {
    data[0] = 1u;
}

@vertex
fn vs_main() -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0);
}
`)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name     string
		stage    ir.ShaderStage
		bindings map[ir.ResourceBinding]hlsl.BindTarget
	}{
		{"vs_main", ir.StageVertex, map[ir.ResourceBinding]hlsl.BindTarget{}},
		{"cs_main", ir.StageCompute, map[ir.ResourceBinding]hlsl.BindTarget{{Group: 0, Binding: 0}: {}}},
	} {
		opts := hlsl.Options{BindingMap: c.bindings, EntryPoint: &backend.EntryPointSelector{Stage: c.stage, Name: c.name}}
		if _, _, err := hlsl.Compile(module.IR, opts); !errors.Is(err, backend.ErrMissingBinding) {
			t.Errorf("%s of the whole module: error %v, want backend.ErrMissingBinding", c.name, err)
		}
		if _, _, err := hlsl.Compile(ForEntryPoint(module.IR, c.stage, c.name), opts); err != nil {
			t.Errorf("%s alone: %v", c.name, err)
		}
	}
	if len(module.IR.EntryPoints) != 2 || len(module.IR.GlobalVariables) != 2 {
		t.Errorf("ForEntryPoint changed its argument: %d entry points and %d globals, want 2 and 2",
			len(module.IR.EntryPoints), len(module.IR.GlobalVariables))
	}
	if got := ForEntryPoint(module.IR, ir.StageFragment, "vs_main"); got != module.IR {
		t.Error("ForEntryPoint without the entry point did not return the module itself")
	}
}

func TestBackendError(t *testing.T) {
	if BackendError(nil) != nil {
		t.Error("BackendError(nil) != nil")
	}
	other := errors.New("other")
	if got := BackendError(other); !errors.Is(got, other) || got.Error() != other.Error() {
		t.Errorf("BackendError(other) = %v, want it unchanged", got)
	}
	unresolved := fmt.Errorf("spirv: %w", ir.ErrUnresolvedOverride)
	got := BackendError(unresolved)
	if !errors.Is(got, ErrUnresolvedOverride) || !errors.Is(got, ir.ErrUnresolvedOverride) {
		t.Errorf("BackendError(unresolved) = %v, want both ErrUnresolvedOverride sentinels", got)
	}

	// A backend given a module with overrides that was not specialized.
	module, err := Lower(overrideShader)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := SPIRV(module.IR, spirv.Options{Version: spirv.Version1_3}); !errors.Is(err, ErrUnresolvedOverride) {
		t.Errorf("SPIRV of an unprocessed module: error %v, want ErrUnresolvedOverride", err)
	}
}
