// Package computehazard decides where a backend that orders compute
// dispatches with explicit barriers needs one (VAL-008).
//
// WebGPU orders the dispatches of a compute pass: each sees the writes of
// the ones before it, and none overwrites what an earlier one still reads.
// A barrier after every dispatch does that, and also serializes dispatches
// that share nothing. A Tracker instead puts a barrier before a dispatch
// only when the dispatch may read or write something a dispatch since the
// last barrier wrote, or write something one read.
//
// Buffers are known by handle. Textures are bound as views, and two views
// may share an image, so textures count as one resource: a dispatch that
// may write any texture conflicts with any texture access, and the other
// way round.
//
// A Tracker also tells which of the buffer barriers core records between
// dispatches are already covered (Covered): core tracks usage states, not
// barriers, so it fences a read-write storage binding before each of its
// uses, even when a barrier was recorded since its last one.
package computehazard

import "github.com/gogpu/gputypes"

// Kind is how a compute shader may access a binding.
type Kind uint8

const (
	// Read is a binding the shader only reads: a uniform or read-only
	// storage buffer, a sampled or read-only storage texture.
	Read Kind = iota + 1
	// Write is a binding the shader may write: a read-write storage buffer,
	// a write-only or read-write storage texture.
	Write
)

// BindingKind returns how a compute shader may access the resource of entry,
// and false when the entry is not visible to the compute stage, or binds a
// sampler or an acceleration structure, which no dispatch writes.
func BindingKind(entry *gputypes.BindGroupLayoutEntry) (Kind, bool) {
	if entry.Visibility&gputypes.ShaderStageCompute == 0 {
		return 0, false
	}
	switch {
	case entry.Buffer != nil:
		if entry.Buffer.Type == gputypes.BufferBindingTypeStorage {
			return Write, true
		}
		return Read, true
	case entry.StorageTexture != nil:
		if entry.StorageTexture.Access == gputypes.StorageTextureAccessReadOnly {
			return Read, true
		}
		return Write, true
	case entry.Texture != nil:
		return Read, true
	}
	return 0, false
}

// Access is what a dispatch with a bind group bound may read and write.
type Access struct {
	// Buffer handles, each listed once.
	Reads, Writes []uint64
	// Whether the group binds a texture the shader reads, or may write.
	TexReads, TexWrites bool
}

// Add records a bound resource of the given kind. Buffers and texture views
// count; other resources are ignored.
func (a *Access) Add(kind Kind, resource gputypes.BindingResource) {
	switch res := resource.(type) {
	case gputypes.BufferBinding:
		if kind == Write {
			a.Writes = appendHandle(a.Writes, uint64(res.Buffer))
		} else {
			a.Reads = appendHandle(a.Reads, uint64(res.Buffer))
		}
	case gputypes.TextureViewBinding:
		if kind == Write {
			a.TexWrites = true
		} else {
			a.TexReads = true
		}
	}
}

// Limit bounds the buffers a Tracker remembers between two barriers. Past
// it the next dispatch gets a barrier, which keeps every check short.
const Limit = 64

// Tracker follows the dispatches of one compute pass, from Begin to End.
//
// The access of a dispatch is that of every group bound in the pass,
// whether its pipeline uses it or not, and of its indirect buffer.
type Tracker struct {
	active bool
	bound  []*Access

	// What the dispatches since the last barrier wrote and accessed
	// (written is a subset of accessed).
	written, accessed       []uint64
	texWritten, texAccessed bool

	// ordered holds the buffers a barrier of their own was recorded for in
	// the pass (Recorded): what came before the pass is ordered before
	// their later uses.
	ordered []uint64
}

// Begin starts a pass: no group is bound and nothing accessed.
func (t *Tracker) Begin() {
	t.End()
	t.active = true
}

// End ends the pass, or abandons it with the recording it belongs to.
func (t *Tracker) End() {
	t.active = false
	clear(t.bound)
	t.bound = t.bound[:0]
	t.ordered = t.ordered[:0]
	t.Fenced()
}

// Active reports whether a pass is being recorded.
func (t *Tracker) Active() bool { return t.active }

// Fenced forgets every access: the caller recorded a barrier that orders
// every compute write before what follows.
func (t *Tracker) Fenced() {
	t.written = t.written[:0]
	t.accessed = t.accessed[:0]
	t.texWritten, t.texAccessed = false, false
}

// Pending reports whether a dispatch accessed a resource since the last
// barrier.
func (t *Tracker) Pending() bool {
	return len(t.accessed) > 0 || t.texAccessed
}

// Bind records the access of the group bound at index; nil unbinds it.
func (t *Tracker) Bind(index uint32, access *Access) {
	for uint32(len(t.bound)) <= index {
		t.bound = append(t.bound, nil)
	}
	t.bound[index] = access
}

// Conflicts reports whether the next dispatch, with the bound groups and the
// indirect buffer (zero for none), needs a barrier before it.
func (t *Tracker) Conflicts(indirect uint64) bool {
	if len(t.accessed) >= Limit {
		return true
	}
	if indirect != 0 && containsHandle(t.written, indirect) {
		return true
	}
	for _, a := range t.bound {
		if a == nil {
			continue
		}
		if (a.TexWrites && t.texAccessed) || (a.TexReads && t.texWritten) {
			return true
		}
		for _, b := range a.Writes {
			if containsHandle(t.accessed, b) {
				return true
			}
		}
		for _, b := range a.Reads {
			if containsHandle(t.written, b) {
				return true
			}
		}
	}
	return false
}

// Dispatched records the access of a dispatch with the bound groups and the
// indirect buffer (zero for none).
func (t *Tracker) Dispatched(indirect uint64) {
	if indirect != 0 {
		t.accessed = appendHandle(t.accessed, indirect)
	}
	for _, a := range t.bound {
		if a == nil {
			continue
		}
		t.texWritten = t.texWritten || a.TexWrites
		t.texAccessed = t.texAccessed || a.TexWrites || a.TexReads
		for _, b := range a.Writes {
			t.written = appendHandle(t.written, b)
			t.accessed = appendHandle(t.accessed, b)
		}
		for _, b := range a.Reads {
			t.accessed = appendHandle(t.accessed, b)
		}
	}
}

// Recorded notes that a barrier for buffer was recorded in the pass.
func (t *Tracker) Recorded(buffer uint64) {
	if len(t.ordered) < Limit {
		t.ordered = appendHandle(t.ordered, buffer)
	}
}

// Covered reports whether a barrier for buffer from one storage use to
// another, recorded now, would order nothing a barrier has not: one was
// recorded for the buffer in the pass (Recorded), which orders whatever
// came before the pass, and no dispatch accessed it since the last global
// barrier (Fenced), which orders the dispatches before it. A pass not
// being recorded covers nothing.
func (t *Tracker) Covered(buffer uint64) bool {
	return t.active && containsHandle(t.ordered, buffer) && !containsHandle(t.accessed, buffer)
}

func containsHandle(list []uint64, h uint64) bool {
	for _, x := range list {
		if x == h {
			return true
		}
	}
	return false
}

func appendHandle(list []uint64, h uint64) []uint64 {
	if containsHandle(list, h) {
		return list
	}
	return append(list, h)
}
