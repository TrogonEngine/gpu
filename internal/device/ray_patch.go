//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package device

import (
	"errors"
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// Topology is immutable and shared across placement-only refits. Keep no
// pointers to earlier scenes. Each scene owns its own packed GPU buffer.
type rayPlacements struct {
	buffer          hal.Buffer
	geometry, users []uint32
}

type rayPatch struct {
	slots       []uint32
	stride      uint64 // size of an instance record in bytes
	staging     hal.Buffer
	keep, write []hal.BufferCopy
}

// patchPlan checks topology before any allocation on the device. Validate
// the transforms and vertex inputs through the normal cached build path.
func (b *raySceneBuild) patchPlan(parts []RayGeometry, instances []RayInstance, slots []uint32) ([]uint32, error) {
	old := b.previous.placements
	if old.buffer == nil || len(parts) != len(old.users) || len(slots) != len(instances) || len(slots) == 0 {
		return nil, errors.New("wgpu: ray patch requires a live scene, identical geometry layout and nonempty instance edits")
	}
	counts := make([]uint32, len(parts))
	var prior uint32
	for i, slot := range slots {
		if uint64(slot) >= uint64(len(old.geometry)) || (i != 0 && slot <= prior) {
			return nil, fmt.Errorf("wgpu: invalid or unordered ray instance slot %d", slot)
		}
		prior = slot
		g := old.geometry[slot]
		if g != instances[i].Geometry {
			return nil, fmt.Errorf("wgpu: changed geometry assignment at ray instance %d", slot)
		}
		counts[g]++
	}
	reuse := make([]uint32, len(parts))
	for i, g := range parts {
		if (len(g.Vertices) != 0 || g.VertexBuffer != nil) && counts[i] != old.users[i] {
			return nil, fmt.Errorf("wgpu: missing updated placements for ray geometry %d", i)
		}
		reuse[i] = uint32(i + 1)
	}
	b.patch.slots = slots
	return reuse, nil
}

// Emit disjoint runs so the previous buffer and the compact upload can be
// copied without a write-after-write barrier, even for adjacent edits.
func (p *rayPatch) ranges(count uint32) {
	var next uint64
	for i := 0; i < len(p.slots); {
		first := i
		start := uint64(p.slots[i]) * p.stride
		if start > next {
			p.keep = append(p.keep, hal.BufferCopy{SrcOffset: next, DstOffset: next, Size: start - next})
		}
		i++
		for i < len(p.slots) && p.slots[i] == p.slots[i-1]+1 {
			i++
		}
		size := (uint64(i) - uint64(first)) * p.stride
		p.write = append(p.write, hal.BufferCopy{SrcOffset: uint64(first) * p.stride, DstOffset: start, Size: size})
		next = start + size
	}
	if end := uint64(count) * p.stride; end > next {
		p.keep = append(p.keep, hal.BufferCopy{SrcOffset: next, DstOffset: next, Size: end - next})
	}
}

func (b *raySceneBuild) placementBuffer(data []byte, parts []RayGeometry, instances []RayInstance) (hal.Buffer, error) {
	const usage = gputypes.BufferUsageTlasInput | gputypes.BufferUsageCopySrc
	p := &b.placements
	if b.patch.slots == nil {
		buf, err := b.upload(data, usage)
		if err != nil {
			return nil, err
		}
		// Transfer the upload from transient build storage into scene ownership.
		b.buffers = b.buffers[:len(b.buffers)-1]
		p.buffer = buf
		p.geometry = make([]uint32, len(instances))
		p.users = make([]uint32, len(parts))
		for i, in := range instances {
			p.geometry[i] = in.Geometry
			p.users[in.Geometry]++
		}
		return buf, nil
	}
	old := b.previous.placements
	p.geometry, p.users = old.geometry, old.users
	b.instanceCount = b.previous.instanceCount
	staging, err := b.upload(data, gputypes.BufferUsageCopySrc)
	if err != nil {
		return nil, err
	}
	dst, err := b.buffer(uint64(b.instanceCount)*b.patch.stride, usage|gputypes.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	b.buffers = b.buffers[:len(b.buffers)-1]
	p.buffer = dst
	b.patch.staging = staging
	b.patch.ranges(b.instanceCount)
	return dst, nil
}

func (b *raySceneBuild) encodePatch(enc hal.CommandEncoder) {
	p := &b.patch
	if p.staging == nil {
		return
	}
	dst := b.placements.buffer
	if len(p.keep) > 0 {
		enc.CopyBufferToBuffer(b.previous.placements.buffer, dst, p.keep)
	}
	enc.CopyBufferToBuffer(p.staging, dst, p.write)
	// Make this scene usable both by the imminent TLAS build and as a
	// transfer source for subsequent independently submitted patches.
	enc.TransitionBuffers([]hal.BufferBarrier{{Buffer: dst, Usage: hal.BufferUsageTransition{
		OldUsage: gputypes.BufferUsageCopyDst, NewUsage: gputypes.BufferUsageTlasInput | gputypes.BufferUsageCopySrc,
	}}})
}
