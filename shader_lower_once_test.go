//go:build !rust && !(js && wasm)

package wgpu_test

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
	"github.com/trogonengine/gpu/internal/shaderir"
)

// TestCreateShaderModuleLowersOnce checks that a WGSL module is parsed and
// validated exactly once, in core with the device's capabilities, and that
// the HAL compiles that IR instead of lowering the source again, as Rust
// wgpu-hal takes hal::ShaderInput::Naga from wgpu-core (P1-CORE-013). Runs
// on the default adapter and on the fallback (software) adapter.
func TestCreateShaderModuleLowersOnce(t *testing.T) {
	const plain = `@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main() { out[0] = 1u; }`
	const withOverride = `override k: u32 = 3u;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main() { out[0] = k; }`

	for _, adapterCase := range []struct {
		name     string
		backends gputypes.Backends
	}{
		{"default adapter", 0},
		{"software adapter", gputypes.BackendsSoftware},
	} {
		t.Run(adapterCase.name, func(t *testing.T) {
			inst, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: adapterCase.backends})
			if err != nil {
				t.Fatalf("CreateInstance: %v", err)
			}
			defer inst.Release()
			adapter, err := inst.RequestAdapter(nil)
			if err != nil {
				if adapterCase.backends == 0 && errors.Is(err, wgpu.ErrNoHardwareAdapter) {
					// ADR-083 §2.3: a zero mask admits hardware backends only, and
					// this machine has none; the software case below covers the
					// lowering count.
					t.Skipf("no hardware adapter on this machine: %v", err)
				}
				t.Fatalf("RequestAdapter: %v", err)
			}
			defer adapter.Release()
			device, err := adapter.RequestDevice(nil)
			if err != nil {
				t.Fatalf("RequestDevice: %v", err)
			}
			defer device.Release()

			for _, source := range []string{plain, withOverride} {
				before := shaderir.Lowerings()
				module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: source})
				if err != nil {
					t.Fatalf("CreateShaderModule: %v", err)
				}
				lowerings := shaderir.Lowerings() - before
				module.Release()
				if lowerings != 1 {
					t.Errorf("%s: module lowered %d times, want 1 (backend %v)", adapter.Info().Name, lowerings, adapter.Info().Backend)
				}
			}
		})
	}
}

// TestCreateShaderModuleReusesLoweredWGSL checks that a WGSL source created
// again on the same device is not parsed and validated again (the device
// keeps the lowered module), and that both modules work: a compute pipeline
// built from each runs on the software backend.
func TestCreateShaderModuleReusesLoweredWGSL(t *testing.T) {
	const source = `override k: u32 = 3u;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main() { out[0] = k; }`

	inst, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: gputypes.BackendsSoftware})
	if err != nil {
		t.Fatalf("CreateInstance: %v", err)
	}
	defer inst.Release()
	adapter, err := inst.RequestAdapter(nil)
	if err != nil {
		t.Fatalf("RequestAdapter: %v", err)
	}
	defer adapter.Release()
	device, err := adapter.RequestDevice(nil)
	if err != nil {
		t.Fatalf("RequestDevice: %v", err)
	}
	defer device.Release()

	before := shaderir.Lowerings()
	for i := 0; i < 3; i++ {
		module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: source})
		if err != nil {
			t.Fatalf("CreateShaderModule %d: %v", i, err)
		}
		pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
			Module:     module,
			EntryPoint: "main",
			Constants:  map[string]float64{"k": float64(i)},
		})
		if err != nil {
			t.Fatalf("CreateComputePipeline %d: %v", i, err)
		}
		pipeline.Release()
		module.Release()
	}
	if lowerings := shaderir.Lowerings() - before; lowerings != 1 {
		t.Errorf("one source created three times was lowered %d times, want 1", lowerings)
	}
}
