// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal/computehazard"
)

// computeBarriers decides where a compute pass needs a UAV barrier between
// its dispatches (VAL-008, computehazard): before a dispatch that may read
// or write what an earlier dispatch of the pass wrote, write what one read,
// or read its arguments from a buffer one wrote, and at the end of a pass
// whose dispatches accessed anything since the last barrier, which orders
// them before whatever the command list records next, as the barrier after
// every dispatch did.
//
// The barrier is the global one (a UAV barrier with no resource): drivers
// wait for the dispatches in flight either way, textures are tracked as one
// resource, and a resource barrier needs the resource in the UAV state,
// which a buffer read through a SRV is not. A group whose access is not
// known (BindGroup.accessKnown) gets the barrier before and after every
// dispatch it is bound for, as before the tracker.
//
// The tracker is not told about core's transition barriers: those order
// only the resources they name, so what the dispatches before them wrote is
// still pending for the others.
type computeBarriers struct {
	hazards computehazard.Tracker

	// unknown has a bit set for each bound group whose access is not known.
	unknown uint64
	// unknownPending reports whether a dispatch with such a group bound ran
	// since the last barrier.
	unknownPending bool
}

// begin starts a pass: no group is bound and nothing accessed.
func (c *computeBarriers) begin() {
	c.hazards.Begin()
	c.unknown = 0
	c.unknownPending = false
}

// bind records the group bound at index.
// Indices past 62 share the last bit, which only binding a group of unknown
// access changes.
func (c *computeBarriers) bind(index uint32, bg *BindGroup) {
	known := true
	if bg == nil {
		c.hazards.Bind(index, nil)
	} else {
		c.hazards.Bind(index, &bg.access)
		known = bg.accessKnown
	}
	bit := uint64(1) << min(index, 63)
	switch {
	case !known:
		c.unknown |= bit
	case index < 63:
		c.unknown &^= bit
	}
}

// before reports whether the next dispatch, with the bound groups and the
// indirect buffer (zero for none), needs a barrier before it, and if so
// counts the barrier as recorded.
func (c *computeBarriers) before(indirect uint64) bool {
	conflicts := c.unknownPending ||
		(c.unknown != 0 && c.hazards.Pending()) ||
		c.hazards.Conflicts(indirect)
	if conflicts {
		c.fenced()
	}
	return conflicts
}

// dispatched records the access of the dispatch just recorded.
func (c *computeBarriers) dispatched(indirect uint64) {
	c.hazards.Dispatched(indirect)
	if c.unknown != 0 {
		c.unknownPending = true
	}
}

// end reports whether the pass owes a barrier at its end, and ends it.
func (c *computeBarriers) end() bool {
	owed := c.unknownPending || c.hazards.Pending()
	c.hazards.End()
	c.unknown = 0
	c.unknownPending = false
	return owed
}

// fenced forgets every access: a barrier was recorded.
func (c *computeBarriers) fenced() {
	c.hazards.Fenced()
	c.unknownPending = false
}

// newBindGroupAccess derives what a dispatch with a group of the layout bound
// may read and write from the group's entries. known is false when a binding
// a compute shader can reach has a kind the tracker does not follow, or its
// entry does not bind the resource the layout expects: the encoder then
// fences every dispatch the group is bound for.
func newBindGroupAccess(layout []BindGroupLayoutEntry, entries []gputypes.BindGroupEntry) (access computehazard.Access, known bool) {
	known = true
	for i := range layout {
		le := &layout[i]
		if le.Visibility&gputypes.ShaderStageCompute == 0 {
			continue
		}
		switch le.Type {
		case BindingTypeSampler, BindingTypeComparisonSampler, BindingTypeAccelerationStructure:
			// Shaders only read a scene. Its builds record their own barriers.
			continue
		}
		entry, ok := findBindGroupEntry(entries, le.Binding)
		if !ok || le.computeAccess == 0 {
			known = false
			continue
		}
		switch res := entry.Resource.(type) {
		case gputypes.BufferBinding:
			if res.Buffer == 0 || le.Type == BindingTypeSampledTexture || le.Type == BindingTypeStorageTexture {
				known = false
				continue
			}
		case gputypes.TextureViewBinding:
			if res.TextureView == 0 || (le.Type != BindingTypeSampledTexture && le.Type != BindingTypeStorageTexture) {
				known = false
				continue
			}
		default:
			known = false
			continue
		}
		access.Add(le.computeAccess, entry.Resource)
	}
	return access, known
}
