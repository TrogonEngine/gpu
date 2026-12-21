// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/computehazard"
)

// CreateBindGroupLayout records how a compute shader may access each
// binding, and CreateBindGroup what a dispatch with the group bound may read
// and write. The device has no view heap, so no call reaches a driver.
func TestCreateBindGroupAccess(t *testing.T) {
	dev := &Device{}
	rw, ro, ub, vertexOnly := &Buffer{size: 64}, &Buffer{size: 64}, &Buffer{size: 64}, &Buffer{size: 64}
	sampled, storage := &TextureView{}, &TextureView{}
	smp := &Sampler{}
	register(&dev.handles, rw, ro, ub, vertexOnly, sampled, storage, smp)

	compute := gputypes.ShaderStageCompute
	layoutOf := func(t *testing.T, entries ...gputypes.BindGroupLayoutEntry) *BindGroupLayout {
		t.Helper()
		l, err := dev.CreateBindGroupLayout(&hal.BindGroupLayoutDescriptor{Entries: entries})
		if err != nil {
			t.Fatal(err)
		}
		return l.(*BindGroupLayout)
	}
	groupOf := func(t *testing.T, layout *BindGroupLayout, entries ...gputypes.BindGroupEntry) *BindGroup {
		t.Helper()
		g, err := dev.CreateBindGroup(&hal.BindGroupDescriptor{Layout: layout, Entries: entries})
		if err != nil {
			t.Fatal(err)
		}
		return g.(*BindGroup)
	}

	t.Run("buffers", func(t *testing.T) {
		layout := layoutOf(t,
			gputypes.BindGroupLayoutEntry{Binding: 3, Visibility: gputypes.ShaderStageVertex, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
			gputypes.BindGroupLayoutEntry{Binding: 0, Visibility: compute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
			gputypes.BindGroupLayoutEntry{Binding: 1, Visibility: compute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeReadOnlyStorage}},
			gputypes.BindGroupLayoutEntry{Binding: 2, Visibility: compute | gputypes.ShaderStageFragment, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform}},
		)
		wantKinds := map[uint32]computehazard.Kind{0: computehazard.Write, 1: computehazard.Read, 2: computehazard.Read, 3: 0}
		for _, e := range layout.entries {
			if e.computeAccess != wantKinds[e.Binding] {
				t.Errorf("binding %d: computeAccess = %d, want %d", e.Binding, e.computeAccess, wantKinds[e.Binding])
			}
		}
		g := groupOf(t, layout, bufferEntry(0, rw), bufferEntry(1, ro), bufferEntry(2, ub), bufferEntry(3, vertexOnly))
		if !g.accessKnown {
			t.Fatal("a group of buffers has an unknown access")
		}
		wantReads := []uint64{uint64(ro.NativeHandle()), uint64(ub.NativeHandle())}
		if !slices.Equal(g.access.Writes, []uint64{uint64(rw.NativeHandle())}) || !slices.Equal(g.access.Reads, wantReads) || g.access.TexReads || g.access.TexWrites {
			t.Fatalf("access = %+v", g.access)
		}
	})

	t.Run("textures", func(t *testing.T) {
		layout := layoutOf(t,
			gputypes.BindGroupLayoutEntry{Binding: 0, Visibility: compute, Texture: &gputypes.TextureBindingLayout{}},
			gputypes.BindGroupLayoutEntry{Binding: 1, Visibility: compute, Sampler: &gputypes.SamplerBindingLayout{}},
			gputypes.BindGroupLayoutEntry{Binding: 2, Visibility: compute, StorageTexture: &gputypes.StorageTextureBindingLayout{Access: gputypes.StorageTextureAccessReadOnly}},
		)
		g := groupOf(t, layout, textureEntry(0, sampled), samplerEntry(1, smp), textureEntry(2, storage))
		if !g.accessKnown || !g.access.TexReads || g.access.TexWrites || g.access.Reads != nil || g.access.Writes != nil {
			t.Fatalf("read-only textures: access = %+v, known = %v", g.access, g.accessKnown)
		}

		layout = layoutOf(t, gputypes.BindGroupLayoutEntry{Binding: 0, Visibility: compute, StorageTexture: &gputypes.StorageTextureBindingLayout{Access: gputypes.StorageTextureAccessWriteOnly}})
		g = groupOf(t, layout, textureEntry(0, storage))
		if !g.accessKnown || !g.access.TexWrites {
			t.Fatalf("storage texture: access = %+v, known = %v", g.access, g.accessKnown)
		}
	})
}

// A binding a compute shader reaches whose resource the tracker cannot read
// makes the group's access unknown; bindings no compute shader reaches and
// samplers do not.
func TestNewBindGroupAccessUnknown(t *testing.T) {
	compute := gputypes.ShaderStageCompute
	buffer := gputypes.BindGroupEntry{Binding: 0, Resource: gputypes.BufferBinding{Buffer: 5}}
	view := gputypes.BindGroupEntry{Binding: 0, Resource: gputypes.TextureViewBinding{TextureView: 6}}
	tests := []struct {
		name   string
		layout BindGroupLayoutEntry
		entry  gputypes.BindGroupEntry
		known  bool
	}{
		{"storage buffer", BindGroupLayoutEntry{Type: BindingTypeStorageBuffer, Visibility: compute, computeAccess: computehazard.Write}, buffer, true},
		{"vertex only", BindGroupLayoutEntry{Type: BindingTypeStorageBuffer, Visibility: gputypes.ShaderStageVertex}, view, true},
		{"sampler", BindGroupLayoutEntry{Type: BindingTypeSampler, Visibility: compute}, buffer, true},
		{"no kind", BindGroupLayoutEntry{Type: BindingTypeStorageBuffer, Visibility: compute}, buffer, false},
		{"no entry", BindGroupLayoutEntry{Binding: 1, Type: BindingTypeStorageBuffer, Visibility: compute, computeAccess: computehazard.Write}, buffer, false},
		{"zero buffer", BindGroupLayoutEntry{Type: BindingTypeStorageBuffer, Visibility: compute, computeAccess: computehazard.Write}, gputypes.BindGroupEntry{Resource: gputypes.BufferBinding{}}, false},
		{"buffer for texture", BindGroupLayoutEntry{Type: BindingTypeStorageTexture, Visibility: compute, computeAccess: computehazard.Write}, buffer, false},
		{"zero view", BindGroupLayoutEntry{Type: BindingTypeSampledTexture, Visibility: compute, computeAccess: computehazard.Read}, gputypes.BindGroupEntry{Resource: gputypes.TextureViewBinding{}}, false},
		{"texture for buffer", BindGroupLayoutEntry{Type: BindingTypeStorageBuffer, Visibility: compute, computeAccess: computehazard.Write}, view, false},
		{"sampler for buffer", BindGroupLayoutEntry{Type: BindingTypeUniformBuffer, Visibility: compute, computeAccess: computehazard.Read}, gputypes.BindGroupEntry{Resource: gputypes.SamplerBinding{Sampler: 7}}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			access, known := newBindGroupAccess([]BindGroupLayoutEntry{tt.layout}, []gputypes.BindGroupEntry{tt.entry})
			if known != tt.known {
				t.Fatalf("known = %v, want %v (access %+v)", known, tt.known, access)
			}
			if !known && (access.Reads != nil || access.Writes != nil || access.TexReads || access.TexWrites) {
				t.Fatalf("an unknown binding added access %+v", access)
			}
		})
	}
}

// barrierStep is one command of a compute pass in TestComputeBarriers.
type barrierStep struct {
	bind     uint32 // index to bind group at, when group or unbind is set
	group    *BindGroup
	unbind   bool
	indirect uint64 // dispatch's indirect buffer, zero for none
}

// TestComputeBarriers checks which dispatches of a pass get a UAV barrier
// before them ('B') and which do not ('-'), and whether the pass owes one at
// its end (a trailing 'E').
func TestComputeBarriers(t *testing.T) {
	known := func(a computehazard.Access) *BindGroup { return &BindGroup{access: a, accessKnown: true} }
	writeA := known(computehazard.Access{Writes: []uint64{1}})
	writeB := known(computehazard.Access{Writes: []uint64{2}})
	readA := known(computehazard.Access{Reads: []uint64{1}})
	readB := known(computehazard.Access{Reads: []uint64{2}})
	texWrite := known(computehazard.Access{TexWrites: true})
	texRead := known(computehazard.Access{TexReads: true})
	unknown := &BindGroup{}

	dispatch := barrierStep{}
	bind := func(index uint32, g *BindGroup) barrierStep { return barrierStep{bind: index, group: g} }
	indirect := func(buffer uint64) barrierStep { return barrierStep{indirect: buffer} }

	tests := []struct {
		name  string
		steps []barrierStep
		want  string
	}{
		{"empty pass", nil, ""},
		{"no groups", []barrierStep{dispatch, dispatch}, "--"},
		{"independent writes", []barrierStep{bind(0, writeA), dispatch, bind(0, writeB), dispatch}, "--E"},
		{"read after write", []barrierStep{bind(0, writeA), dispatch, bind(0, readA), dispatch}, "-BE"},
		{"write after write", []barrierStep{bind(0, writeA), dispatch, dispatch}, "-BE"},
		{"write after read", []barrierStep{bind(0, readA), dispatch, bind(0, writeA), dispatch}, "-BE"},
		{"read after read", []barrierStep{bind(0, readA), dispatch, bind(1, readB), dispatch}, "--E"},
		{"two groups", []barrierStep{bind(0, writeA), bind(1, readB), dispatch, bind(0, writeB), dispatch}, "-BE"},
		{"unbound writer", []barrierStep{bind(0, writeA), dispatch, {bind: 0, unbind: true}, bind(1, writeB), dispatch, bind(0, readB), dispatch}, "--BE"},
		{"indirect after write", []barrierStep{bind(0, writeA), dispatch, bind(0, readB), indirect(1)}, "-BE"},
		{"indirect of untouched buffer", []barrierStep{bind(0, writeA), dispatch, bind(0, readB), indirect(3)}, "--E"},
		{"write after indirect", []barrierStep{indirect(1), bind(0, writeA), dispatch}, "-BE"},
		{"texture read after write", []barrierStep{bind(0, texWrite), dispatch, bind(0, texRead), dispatch}, "-BE"},
		{"texture reads", []barrierStep{bind(0, texRead), dispatch, dispatch}, "--E"},
		{"unknown first", []barrierStep{bind(0, unknown), dispatch, dispatch}, "-BE"},
		{"unknown after access", []barrierStep{bind(0, readA), dispatch, bind(1, unknown), dispatch}, "-BE"},
		{"after unknown", []barrierStep{bind(0, unknown), dispatch, bind(0, readA), dispatch, bind(0, readB), dispatch}, "-B-E"},
		{"unknown rebound known", []barrierStep{bind(2, unknown), bind(2, readA), dispatch, dispatch}, "--E"},
		{"unknown unbound", []barrierStep{bind(2, unknown), {bind: 2, unbind: true}, dispatch, dispatch}, "--"},
		{"unknown at a high index", []barrierStep{bind(70, unknown), bind(70, readA), bind(63, readB), dispatch, dispatch}, "-BE"},
	}
	var c computeBarriers
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c.begin()
			var got []byte
			for _, s := range tt.steps {
				switch {
				case s.unbind:
					c.bind(s.bind, nil)
				case s.group != nil:
					c.bind(s.bind, s.group)
				default:
					if c.before(s.indirect) {
						got = append(got, 'B')
					} else {
						got = append(got, '-')
					}
					c.dispatched(s.indirect)
				}
			}
			if c.end() {
				got = append(got, 'E')
			}
			if string(got) != tt.want {
				t.Fatalf("barriers = %q, want %q", got, tt.want)
			}
			if c.hazards.Active() || c.unknown != 0 || c.unknownPending {
				t.Fatalf("end left state behind: %+v", c)
			}
		})
	}
}

// The pass encoder starts the tracker, feeds it the groups it binds and ends
// it. The groups bind no resource and nothing is dispatched, so no call
// reaches the command list.
func TestComputePassTracksBindGroups(t *testing.T) {
	enc := &CommandEncoder{device: &Device{}, isRecording: true}
	enc.compute.unknownPending = true // left over from an abandoned pass
	pass := enc.BeginComputePass(nil).(*ComputePassEncoder)
	if !enc.compute.hazards.Active() || enc.compute.unknownPending {
		t.Fatal("BeginComputePass did not start the tracker afresh")
	}
	pass.SetBindGroup(1, &BindGroup{}, nil)
	if enc.compute.unknown != 1<<1 {
		t.Fatalf("unknown = %#b, want the group at index 1", enc.compute.unknown)
	}
	pass.SetBindGroup(1, &BindGroup{accessKnown: true}, nil)
	if enc.compute.unknown != 0 {
		t.Fatalf("unknown = %#b after binding a known group", enc.compute.unknown)
	}
	pass.End()
	if enc.compute.hazards.Active() {
		t.Fatal("End left the tracker active")
	}
}
