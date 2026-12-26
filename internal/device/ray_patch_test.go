//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package device

import (
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

type patchEncoder struct {
	rayBuildEncoder
	copies   [][]hal.BufferCopy
	barriers []hal.BufferBarrier
}

func (e *patchEncoder) CopyBufferToBuffer(_, _ hal.Buffer, r []hal.BufferCopy) {
	e.copies = append(e.copies, slices.Clone(r))
}
func (e *patchEncoder) TransitionBuffers(barriers []hal.BufferBarrier) {
	e.barriers = append(e.barriers, barriers...)
}

type patchDevice struct {
	rayPlanDevice
	enc patchEncoder
}

func (d *patchDevice) CreateCommandEncoder(*hal.CommandEncoderDescriptor) (hal.CommandEncoder, error) {
	return &d.enc, nil
}

// TestRayPatchUpload patches one instance of three, with the records of
// Vulkan and DirectX 12 and with the longer ones of Metal.
func TestRayPatchUpload(t *testing.T) {
	for _, stride := range []uint64{64, 72} {
		testRayPatchUpload(t, stride)
	}
}

func testRayPatchUpload(t *testing.T, stride uint64) {
	t.Helper()
	_, instances := raySceneFixture()
	dev := &patchDevice{rayPlanDevice: rayPlanDevice{stride: int(stride)}}
	q := &rayPlanQueue{rayBuildQueue: rayBuildQueue{fail: true}}
	b := raySceneBuild{dev: dev, queue: q, limit: 1024}
	b.previous = raySceneSnapshot{
		instanceCount: 3, tlas: new(testRayAS), blas: []rayBLAS{{as: new(testRayAS), address: 10}, {as: new(testRayAS), address: 20}},
		placements: rayPlacements{buffer: new(testRayBuffer), geometry: []uint32{0, 1, 0}, users: []uint32{2, 1}},
	}
	parts := make([]RayGeometry, 2)
	changed := instances[1:2]
	reuse, err := b.patchPlan(parts, changed, []uint32{1})
	if err != nil {
		t.Fatal(err)
	}
	// Reject after recording to exercise cleanup of both staging and destination.
	err = b.create(parts, changed, 0, reuse)
	b.cleanup()
	if err == nil || dev.buffers != 0 || dev.freed != 1 {
		t.Fatalf("submission %v, remaining buffers %d, freed %d", err, dev.buffers, dev.freed)
	}
	if !slices.Equal(q.uploads, []int{int(stride)}) || !slices.Equal(dev.addresses, []uint64{20}) {
		t.Fatal(q.uploads, dev.addresses)
	}
	cp := dev.enc.copies
	if len(cp) != 2 || !slices.Equal(cp[0], []hal.BufferCopy{{Size: stride}, {SrcOffset: 2 * stride, DstOffset: 2 * stride, Size: stride}}) || !slices.Equal(cp[1], []hal.BufferCopy{{DstOffset: stride, Size: stride}}) {
		t.Fatal(cp)
	}
	if len(dev.enc.barriers) != 1 || dev.enc.barriers[0].Usage.NewUsage != gputypes.BufferUsageCopySrc|gputypes.BufferUsageTlasInput {
		t.Fatal(dev.enc.barriers)
	}
	if len(b.builds) != 1 || b.builds[0].SourceAccelerationStructure != b.previous.tlas || b.instanceCount != 3 {
		t.Fatal("lost previous TLAS or changed the instance count")
	}
	if parts := b.builds[0].Entries.Instances.Structures; !slices.Equal(parts, []hal.AccelerationStructure{b.previous.blas[0].as, b.previous.blas[1].as}) {
		t.Fatalf("the build names the structures %v", parts)
	}
}

func TestRayPatchValidation(t *testing.T) {
	geometry, instances := raySceneFixture()
	b := raySceneBuild{}
	b.previous.placements = rayPlacements{buffer: new(testRayBuffer), geometry: []uint32{0, 1, 0}, users: []uint32{2, 1}}
	geometry[1] = RayGeometry{}
	for _, slots := range [][]uint32{nil, {0}, {0, 0}, {2, 0}, {0, 1}, {0, 3}} {
		edits := []RayInstance{instances[0], instances[2]}
		if _, err := b.patchPlan(geometry, edits[:len(slots)], slots); err == nil {
			t.Fatalf("accepted incomplete or invalid slots %v", slots)
		}
	}
	reuse, err := b.patchPlan(geometry, []RayInstance{instances[0], instances[2]}, []uint32{0, 2})
	if err != nil || !slices.Equal(reuse, []uint32{1, 2}) {
		t.Fatal(reuse, err)
	}
}

func TestRayPatchRanges(t *testing.T) {
	p := rayPatch{stride: 64, slots: []uint32{0, 1, 8, 9, 10, 11}}
	p.ranges(12)
	if !slices.Equal(p.keep, []hal.BufferCopy{{SrcOffset: 128, DstOffset: 128, Size: 384}}) ||
		!slices.Equal(p.write, []hal.BufferCopy{{Size: 128}, {SrcOffset: 128, DstOffset: 512, Size: 256}}) {
		t.Fatal(p)
	}
}
