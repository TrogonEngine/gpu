//go:build ((windows && (386 || amd64 || arm64)) || (((linux && !android) || darwin) && (amd64 || arm64)) || (android && arm64)) && !rust && !(js && wasm) && !wgpu_nosoftware

package wgpu_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
)

func TestMemoryBudgetWithoutReport(t *testing.T) {
	inst, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: gputypes.BackendsSoftware})
	if err != nil {
		t.Fatal(err)
	}
	defer inst.Release()
	a := inst.EnumerateAdapters()[0]
	if _, _, ok := a.MemoryBudget(); ok {
		t.Fatal("the software backend reported a budget")
	}
	a.Release()
	if _, _, ok := a.MemoryBudget(); ok {
		t.Fatal("a released adapter reported a budget")
	}
}

// The change of use is only logged: a driver that shares system memory
// reports what the whole system uses.
func TestMemoryBudgetVulkan(t *testing.T) {
	inst, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: gputypes.BackendsVulkan})
	if err != nil {
		t.Skip(err)
	}
	defer inst.Release()
	a, err := inst.RequestAdapter(nil)
	if err != nil {
		t.Skip(err)
	}
	defer a.Release()
	budget, before, ok := a.MemoryBudget()
	if !ok {
		t.Skip("the driver has no VK_EXT_memory_budget")
	}
	if budget == 0 || budget < before {
		t.Fatalf("budget %d with %d in use", budget, before)
	}
	dev, err := a.RequestDevice(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Release()
	const size = 64 << 20
	buf, err := dev.CreateBuffer(&wgpu.BufferDescriptor{Size: size, Usage: wgpu.BufferUsageStorage})
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	_, after, _ := a.MemoryBudget()
	t.Logf("%s: budget %d MiB, use %d -> %d MiB", a.Info().Name, budget>>20, before>>20, after>>20)
}
