package computehazard

import (
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
)

func TestBindingKind(t *testing.T) {
	compute := gputypes.ShaderStageCompute
	for _, tc := range []struct {
		name  string
		entry gputypes.BindGroupLayoutEntry
		kind  Kind
		ok    bool
	}{
		{"storage", gputypes.BindGroupLayoutEntry{Visibility: compute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}}, Write, true},
		{"read-only storage", gputypes.BindGroupLayoutEntry{Visibility: compute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeReadOnlyStorage}}, Read, true},
		{"uniform", gputypes.BindGroupLayoutEntry{Visibility: compute | gputypes.ShaderStageVertex, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform}}, Read, true},
		{"write-only storage texture", gputypes.BindGroupLayoutEntry{Visibility: compute, StorageTexture: &gputypes.StorageTextureBindingLayout{Access: gputypes.StorageTextureAccessWriteOnly}}, Write, true},
		{"read-write storage texture", gputypes.BindGroupLayoutEntry{Visibility: compute, StorageTexture: &gputypes.StorageTextureBindingLayout{Access: gputypes.StorageTextureAccessReadWrite}}, Write, true},
		{"read-only storage texture", gputypes.BindGroupLayoutEntry{Visibility: compute, StorageTexture: &gputypes.StorageTextureBindingLayout{Access: gputypes.StorageTextureAccessReadOnly}}, Read, true},
		{"sampled texture", gputypes.BindGroupLayoutEntry{Visibility: compute, Texture: &gputypes.TextureBindingLayout{}}, Read, true},
		{"sampler", gputypes.BindGroupLayoutEntry{Visibility: compute, Sampler: &gputypes.SamplerBindingLayout{}}, 0, false},
		{"fragment storage", gputypes.BindGroupLayoutEntry{Visibility: gputypes.ShaderStageFragment, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}}, 0, false},
	} {
		kind, ok := BindingKind(&tc.entry)
		if kind != tc.kind || ok != tc.ok {
			t.Errorf("%s: BindingKind = %v, %v; want %v, %v", tc.name, kind, ok, tc.kind, tc.ok)
		}
	}
}

func TestAccessAdd(t *testing.T) {
	var a Access
	a.Add(Write, gputypes.BufferBinding{Buffer: 10})
	a.Add(Write, gputypes.BufferBinding{Buffer: 10, Offset: 256}) // same buffer, another range
	a.Add(Read, gputypes.BufferBinding{Buffer: 11})
	a.Add(Read, gputypes.SamplerBinding{Sampler: 12})
	if !slices.Equal(a.Writes, []uint64{10}) || !slices.Equal(a.Reads, []uint64{11}) || a.TexWrites || a.TexReads {
		t.Fatalf("buffers: %+v", a)
	}
	a.Add(Read, gputypes.TextureViewBinding{TextureView: 13})
	if !a.TexReads || a.TexWrites {
		t.Fatalf("texture read: %+v", a)
	}
	a.Add(Write, gputypes.TextureViewBinding{TextureView: 14})
	if !a.TexWrites {
		t.Fatalf("texture write: %+v", a)
	}
}

// A dispatch needs a barrier before it exactly when it touches something an
// earlier dispatch since the last barrier wrote, or writes something one
// read.
func TestTrackerConflicts(t *testing.T) {
	writes := func(b ...uint64) *Access { return &Access{Writes: b} }
	reads := func(b ...uint64) *Access { return &Access{Reads: b} }
	texWrite := &Access{TexWrites: true}
	texRead := &Access{TexReads: true}

	for _, tc := range []struct {
		name          string
		first, second *Access
		indirect      uint64
		want          bool
	}{
		{"read after write", writes(1), reads(1), 0, true},
		{"write after write", writes(1), writes(1), 0, true},
		{"write after read", reads(1), writes(1), 0, true},
		{"read after read", reads(1), reads(1), 0, false},
		{"disjoint writes", writes(1), writes(2), 0, false},
		{"read of another buffer", writes(1), reads(2), 0, false},
		{"indirect after write", writes(1), nil, 1, true},
		{"indirect of another buffer", writes(1), nil, 2, false},
		{"texture read after write", texWrite, texRead, 0, true},
		{"texture write after read", texRead, texWrite, 0, true},
		{"texture reads", texRead, texRead, 0, false},
		{"texture write after buffer write", writes(1), texWrite, 0, false},
	} {
		var tr Tracker
		tr.Bind(0, tc.first)
		if tr.Conflicts(0) {
			t.Fatalf("%s: the first dispatch of a pass needs a barrier", tc.name)
		}
		tr.Dispatched(0)
		tr.Bind(0, tc.second)
		if got := tr.Conflicts(tc.indirect); got != tc.want {
			t.Errorf("%s: Conflicts = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestTrackerBindFenceReset(t *testing.T) {
	var tr Tracker
	tr.Bind(2, &Access{Writes: []uint64{1}})
	if len(tr.bound) != 3 || tr.bound[0] != nil || tr.bound[1] != nil {
		t.Fatalf("bound = %v", tr.bound)
	}
	tr.Dispatched(0)
	tr.Dispatched(5) // a second dispatch adds nothing twice, and its indirect buffer
	if !slices.Equal(tr.written, []uint64{1}) || !slices.Equal(tr.accessed, []uint64{1, 5}) {
		t.Fatalf("written = %v, accessed = %v", tr.written, tr.accessed)
	}
	// A group bound at another index leaves the writer bound.
	tr.Bind(0, &Access{Reads: []uint64{9}})
	if !tr.Conflicts(0) {
		t.Fatal("a group bound earlier in the pass was forgotten")
	}
	tr.Bind(2, nil)
	tr.Dispatched(0)
	tr.Fenced()
	if tr.Pending() || tr.Conflicts(0) {
		t.Fatal("a barrier left accesses behind")
	}
	tr.Bind(0, &Access{TexReads: true})
	tr.Dispatched(0)
	if !tr.Pending() {
		t.Fatal("a texture read is not pending")
	}
	tr.Begin()
	if len(tr.bound) != 0 || tr.Pending() || !tr.Active() {
		t.Fatal("a new pass kept the last one's state")
	}
	tr.End()
	if tr.Active() {
		t.Fatal("End left the pass active")
	}
}

// A storage barrier core records is covered once the buffer had a barrier
// of its own in the pass and no dispatch accessed it since a global one.
func TestTrackerCovered(t *testing.T) {
	var tr Tracker
	tr.Recorded(1)
	if tr.Covered(1) {
		t.Fatal("a buffer is covered outside a pass")
	}
	tr.Begin()
	if tr.Covered(1) {
		t.Fatal("Begin kept the buffers of the last pass")
	}
	tr.Bind(0, &Access{Writes: []uint64{1}})
	tr.Dispatched(0)
	if tr.Covered(1) {
		t.Fatal("the first barrier of a buffer in the pass is covered")
	}
	tr.Recorded(1)
	if tr.Covered(1) {
		t.Fatal("a buffer accessed since the last global barrier is covered")
	}
	tr.Fenced()
	if !tr.Covered(1) {
		t.Fatal("a fenced buffer with a barrier in the pass is not covered")
	}
	if tr.Covered(2) {
		t.Fatal("a buffer without a barrier in the pass is covered")
	}
	for i := range Limit + 1 {
		tr.Recorded(uint64(100 + i))
	}
	if !tr.Covered(100+Limit-2) || tr.Covered(100+Limit) {
		t.Fatal("the buffers with a barrier are not bounded by Limit")
	}
}

func TestTrackerLimit(t *testing.T) {
	var tr Tracker
	for i := range Limit {
		tr.Bind(0, &Access{Writes: []uint64{uint64(i + 1)}})
		if tr.Conflicts(0) {
			t.Fatalf("dispatch %d writing its own buffer needs a barrier", i)
		}
		tr.Dispatched(0)
	}
	tr.Bind(0, nil)
	if !tr.Conflicts(0) {
		t.Fatal("a pass past the tracking limit got no barrier")
	}
}

func BenchmarkTrackerDispatch(b *testing.B) {
	var tr Tracker
	groups := []*Access{{Writes: []uint64{1}, Reads: []uint64{2, 3}}, {Reads: []uint64{4}, TexReads: true}}
	for i, g := range groups {
		tr.Bind(uint32(i), g)
	}
	b.ReportAllocs()
	for b.Loop() {
		if tr.Conflicts(0) {
			tr.Fenced()
		}
		tr.Dispatched(0)
	}
}
