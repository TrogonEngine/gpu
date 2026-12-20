//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package device

import (
	"errors"
	"testing"

	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
)

// Inject a scratch failure after allocating a BLAS and a TLAS. The TLAS
// must be destroyed first, even on this partial construction path.
func TestRaySceneFailedAllocation(t *testing.T) {
	dev := &rayBuildDevice{}
	b := raySceneBuild{dev: dev, limit: 1024}
	if err := b.add(&hal.AccelerationStructureEntries{}, hal.AccelerationStructureFormatBottomLevel, nil); err != nil {
		t.Fatal(err)
	}
	if err := b.add(&hal.AccelerationStructureEntries{}, hal.AccelerationStructureFormatTopLevel, nil); err == nil {
		t.Fatal("expected second scratch allocation to fail")
	}
	b.cleanup()
	if dev.buffers != 0 || len(dev.structures) != 0 {
		t.Fatal("partial build leaked GPU allocations")
	}
}

type rayBuildDevice struct {
	hal.Device
	structures     []hal.AccelerationStructure
	buffers, freed int
}
type testRayBuffer struct{ hal.Buffer }
type testRayCommand struct{ hal.CommandBuffer }
type testRayAS struct{ hal.AccelerationStructure }

func (d *rayBuildDevice) GetAccelerationStructureBuildSizes(*hal.GetAccelerationStructureBuildSizesDescriptor) hal.AccelerationStructureBuildSizes {
	return hal.AccelerationStructureBuildSizes{BuildScratchSize: 512, UpdateScratchSize: 128, AccelerationStructureSize: 64}
}
func (d *rayBuildDevice) CreateAccelerationStructure(*hal.AccelerationStructureDescriptor) (hal.AccelerationStructure, error) {
	as := new(testRayAS)
	d.structures = append(d.structures, as)
	return as, nil
}
func (d *rayBuildDevice) DestroyAccelerationStructure(as hal.AccelerationStructure) {
	i := len(d.structures) - 1
	if d.structures[i] != as {
		panic("wrong acceleration structure destruction order")
	}
	d.structures = d.structures[:i]
}
func (d *rayBuildDevice) CreateBuffer(*hal.BufferDescriptor) (hal.Buffer, error) {
	if d.buffers != 0 {
		return nil, errors.New("scratch allocation failed")
	}
	d.buffers++
	return &testRayBuffer{}, nil
}
func (d *rayBuildDevice) DestroyBuffer(hal.Buffer)            { d.buffers-- }
func (d *rayBuildDevice) FreeCommandBuffer(hal.CommandBuffer) { d.freed++ }
func (d *rayBuildDevice) WaitIdle() error                     { return errors.New("wait failed") }
func (d *rayBuildDevice) CreateCommandEncoder(*hal.CommandEncoderDescriptor) (hal.CommandEncoder, error) {
	return rayBuildEncoder{}, nil
}

type rayBuildEncoder struct{ hal.CommandEncoder }

func (rayBuildEncoder) BeginEncoding(string) error                                             { return nil }
func (rayBuildEncoder) BuildAccelerationStructures([]hal.BuildAccelerationStructureDescriptor) {}
func (rayBuildEncoder) PlaceAccelerationStructureBarrier(hal.AccelerationStructureBarrier)     {}
func (rayBuildEncoder) EndEncoding() (hal.CommandBuffer, error)                                { return &testRayCommand{}, nil }

type rayBuildQueue struct {
	fail bool
}

func (*rayBuildQueue) PollCompleted() uint64                             { return 41 }
func (*rayBuildQueue) WriteFreshBuffer(hal.Buffer, uint64, []byte) error { return nil }
func (q *rayBuildQueue) SubmitOffscreen([]hal.CommandBuffer) (uint64, error) {
	if q.fail {
		return 0, errors.New("submit failed")
	}
	return 42, nil
}

func TestRaySceneBuildRetirement(t *testing.T) {
	for _, fail := range []bool{false, true} {
		dev, q := &rayBuildDevice{}, &rayBuildQueue{fail: fail}
		b := raySceneBuild{dev: dev, queue: q, limit: 1024, destroy: core.NewDestroyQueue()}
		released := 0
		b.previous.ref = core.NewResourceRef("source", func() { released++ })
		src := new(testRayAS)
		if err := b.add(&hal.AccelerationStructureEntries{}, hal.AccelerationStructureFormatTopLevel, src); err != nil {
			t.Fatal(err)
		}
		desc := b.builds[0]
		if desc.Mode != hal.AccelerationStructureBuildModeUpdate || desc.SourceAccelerationStructure != src || desc.DestinationAccelerationStructure == src {
			t.Fatal("expected an out-of-place refit")
		}
		err := b.submit()
		if fail != errors.Is(err, hal.ErrDeviceLost) || !fail && err != nil {
			t.Fatalf("unexpected submit result: %v", err)
		}
		if !fail {
			b.finish(&Device{}).Release()
		}
		b.cleanup()
		b.destroy.Triage(41)
		if !fail && (released != 0 || dev.freed != 0 || dev.buffers != 1 || len(dev.structures) != 1) {
			t.Fatal("resources released before build fence")
		}
		if !fail {
			b.destroy.Triage(42)
		}
		if released != 1 || dev.freed != 1 || dev.buffers != 0 || len(dev.structures) != 0 {
			t.Fatalf("build resources not retired, submit failure=%t", fail)
		}
	}
}
