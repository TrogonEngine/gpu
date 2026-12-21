//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package device

import (
	"errors"

	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
)

// A scene owns a reference per geometry slot, including repeated slots.
// Shared BLASes never retain the scene that originally built them.
type rayBLAS struct {
	as          hal.AccelerationStructure
	address     uint64
	vertexCount uint32
	ref         *core.ResourceRef
}

// Pin the old scene atomically with reading its immutable structures. The
// application can release its copy as soon as we drop the lock.
type raySceneSnapshot struct {
	placements    rayPlacements
	tlas          hal.AccelerationStructure
	instanceCount uint32
	blas          []rayBLAS
	ref           *core.ResourceRef
}

func (s *RayScene) snapshot(d *Device) (raySceneSnapshot, error) {
	if s == nil {
		return raySceneSnapshot{}, core.ErrReleased
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ref == nil {
		return raySceneSnapshot{}, core.ErrReleased
	}
	if d != s.owner {
		return raySceneSnapshot{}, errors.New("wgpu: ray scene belongs to another device")
	}
	s.ref.Clone()
	return raySceneSnapshot{placements: s.placements, tlas: s.tlas, instanceCount: s.instanceCount, blas: s.blas, ref: s.ref}, nil
}

// Transfer the new structures from the build and pin each reused BLAS
// before the build drops its reference to the previous scene. The scene
// retains the packed placements but no scratch buffers or previous TLASes.
func (b *raySceneBuild) finish(d *Device) *RayScene {
	dev, blas := b.dev, b.blas
	placements := b.placements
	b.placements = rayPlacements{}
	tlas := b.structures[len(b.structures)-1]
	for i := range blas {
		if blas[i].ref != nil {
			blas[i].ref.Clone()
			continue
		}
		as := blas[i].as
		blas[i].ref = core.NewResourceRef("RayBLAS", func() { dev.DestroyAccelerationStructure(as) })
	}
	b.structures, b.blas = nil, nil
	ref := core.NewResourceRef("RayScene", func() {
		dev.DestroyAccelerationStructure(tlas)
		if placements.buffer != nil {
			dev.DestroyBuffer(placements.buffer)
		}
		for i := len(blas) - 1; i >= 0; i-- {
			blas[i].ref.Drop()
		}
	})
	if b.submission != 0 {
		// Hold both snapshots, input buffers and scratch until the build
		// completes, even if no bind group is created or the caller drops
		// both scenes immediately. Do not retain a chain of earlier scenes.
		ref.Clone()
		cmd, buffers, source, inputs := b.cmd, b.buffers, b.previous.ref, b.inputRefs
		b.inputRefs = nil
		b.buffers, b.previous = nil, raySceneSnapshot{}
		b.destroy.Defer(b.submission, "ray-scene", func() {
			dev.FreeCommandBuffer(cmd)
			for _, input := range inputs {
				input.Drop()
			}
			for _, buf := range buffers {
				dev.DestroyBuffer(buf)
			}
			if source != nil {
				source.Drop()
			}
			ref.Drop()
		})
		b.destroy.Triage(b.queue.PollCompleted())
	}
	return &RayScene{placements: placements, owner: d, tlas: tlas, instanceCount: b.instanceCount, blas: blas, ref: ref}
}
