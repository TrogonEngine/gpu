// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package resource

import "context"

// ReadInto maps a MapRead buffer at offset, copies len(dst) bytes into
// caller-owned storage and unmaps it. The offset and length follow Map's
// alignment rules. Reuse dst across frames to avoid allocating a fresh
// readback slice. The caller must have exclusive access to the mapping.
func (b *Buffer) ReadInto(ctx context.Context, offset uint64, dst []byte) error {
	switch b.MapState() {
	case MapStateMapped:
		return ErrMapAlreadyMapped
	case MapStatePending:
		return ErrMapAlreadyPending
	}
	size := uint64(len(dst))
	if err := b.Map(ctx, MapModeRead, offset, size); err != nil {
		// A canceled blocking map can leave a pending request. Only
		// cancel a mapping started here, never one owned by the caller.
		if ctx != nil && ctx.Err() != nil && b.MapState() != MapStateUnmapped {
			_ = b.Unmap()
		}
		return err
	}
	r, err := b.MappedRange(offset, size)
	if err != nil {
		_ = b.Unmap()
		return err
	}
	n := copy(dst, r.Bytes())
	r.Release()
	if err := b.Unmap(); err != nil {
		return err
	}
	if n != len(dst) {
		return ErrMapNotMapped
	}
	return nil
}
