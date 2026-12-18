//go:build !(js && wasm)

package software

import (
	"math"
	"sync"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// overrideStagesWGSL has an override in each render stage, so every
// pipeline stage of it is specialized (stageModule).
const overrideStagesWGSL = `
override scale: f32 = 1.0;
override tint: f32 = 0.5;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i] * scale, 0.0, 1.0);
}

@vertex
fn vs2(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i) * scale, 0.0, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4f {
    return vec4f(tint, 0.0, 0.0, 1.0);
}
`

func newOverridePipeline(t testing.TB, dev *Device, sm hal.ShaderModule, vsEntry string, vsConsts, fsConsts map[string]float64) *RenderPipeline {
	t.Helper()
	p, err := createOverridePipeline(dev, sm, vsEntry, vsConsts, fsConsts)
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}
	return p
}

func createOverridePipeline(dev *Device, sm hal.ShaderModule, vsEntry string, vsConsts, fsConsts map[string]float64) (*RenderPipeline, error) {
	p, err := dev.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
		Vertex:    hal.VertexState{Module: sm, EntryPoint: vsEntry, Constants: vsConsts},
		Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
		Fragment: &hal.FragmentState{
			Module: sm, EntryPoint: "fs", Constants: fsConsts,
			Targets: []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}},
		},
	})
	if err != nil {
		return nil, err
	}
	return p.(*RenderPipeline), nil
}

// TestStageModuleCache checks that pipelines of a module with overrides
// share the specialized stage of the same stage, entry point and constants,
// and get their own for any other.
func TestStageModuleCache(t *testing.T) {
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()
	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: overrideStagesWGSL}})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}

	type consts = map[string]float64
	a := newOverridePipeline(t, dev, sm, "vs", consts{"scale": 2, "tint": 1}, nil)
	b := newOverridePipeline(t, dev, sm, "vs", consts{"tint": 1, "scale": 2}, nil)
	if a.vertex == nil || a.vertex != b.vertex {
		t.Errorf("same vertex stage and constants: modules %p and %p, want one shared", a.vertex, b.vertex)
	}
	if a.fragment == nil || a.fragment != b.fragment {
		t.Errorf("same fragment stage: modules %p and %p, want one shared", a.fragment, b.fragment)
	}
	if a.vertex == a.fragment {
		t.Error("vertex and fragment stages share a module")
	}
	for name, p := range map[string]*RenderPipeline{
		"other constant value": newOverridePipeline(t, dev, sm, "vs", consts{"scale": 3, "tint": 1}, nil),
		"fewer constants":      newOverridePipeline(t, dev, sm, "vs", consts{"scale": 2}, nil),
		"negative zero":        newOverridePipeline(t, dev, sm, "vs", consts{"scale": math.Copysign(0, -1), "tint": 1}, nil),
		"other entry point":    newOverridePipeline(t, dev, sm, "vs2", consts{"scale": 2, "tint": 1}, nil),
	} {
		if p.vertex == a.vertex {
			t.Errorf("%s: shares the vertex stage of a different specialization", name)
		}
	}
	c := newOverridePipeline(t, dev, sm, "vs", nil, consts{"tint": 0.25})
	if c.fragment == a.fragment {
		t.Error("fragment stages of different constants share a module")
	}
}

// TestStageModuleCacheBounded checks that a module stops keeping stages
// past maxCachedStages and still specializes each one correctly.
func TestStageModuleCacheBounded(t *testing.T) {
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()
	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: overrideStagesWGSL}})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	for i := range maxCachedStages + 10 {
		newOverridePipeline(t, dev, sm, "vs", map[string]float64{"scale": float64(i)}, nil)
	}
	if n := len(sm.(*ShaderModule).stages); n != maxCachedStages {
		t.Errorf("module keeps %d stages, want %d", n, maxCachedStages)
	}
}

// TestStageModuleCacheConcurrent creates pipelines of one module from
// several goroutines (run with -race): each specialization ends up as one
// module shared by every pipeline of its key.
func TestStageModuleCacheConcurrent(t *testing.T) {
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()
	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: overrideStagesWGSL}})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	const goroutines, perGoroutine = 8, 6
	pipelines := make([][]*RenderPipeline, goroutines)
	var wg sync.WaitGroup
	for g := range goroutines {
		wg.Go(func() {
			for i := range perGoroutine {
				consts := map[string]float64{"scale": float64(i % 3)}
				p, err := createOverridePipeline(dev, sm, "vs", consts, map[string]float64{"tint": float64(i % 3)})
				if err != nil {
					t.Errorf("CreateRenderPipeline: %v", err)
					return
				}
				pipelines[g] = append(pipelines[g], p)
			}
		})
	}
	wg.Wait()
	if t.Failed() {
		return
	}
	for g := range goroutines {
		for i, p := range pipelines[g] {
			want := pipelines[0][i%3]
			if p.vertex != want.vertex || p.fragment != want.fragment {
				t.Errorf("goroutine %d pipeline %d: stages not shared with the first of its constants", g, i)
			}
		}
	}
}

// BenchmarkCreateOverridePipeline measures CreateRenderPipeline of a module
// with overrides, the same stages and constants each time.
func BenchmarkCreateOverridePipeline(b *testing.B) {
	backend := NewBackend()
	instance, _ := backend.CreateInstance(&hal.InstanceDescriptor{})
	defer instance.Destroy()
	adapters := instance.EnumerateAdapters(nil)
	openDev, _ := adapters[0].Adapter.Open(0, gputypes.DefaultLimits())
	defer openDev.Device.Destroy()
	dev := openDev.Device.(*Device)
	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: overrideStagesWGSL}})
	if err != nil {
		b.Fatalf("CreateShaderModule: %v", err)
	}
	vsConsts := map[string]float64{"scale": 0.5}
	fsConsts := map[string]float64{"tint": 0.75}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		newOverridePipeline(b, dev, sm, "vs", vsConsts, fsConsts)
	}
}
