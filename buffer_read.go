// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import "context"

// ReadInto maps a MapRead buffer at offset, copies len(dst) bytes into
// caller-owned storage and unmaps it. The offset and length follow Map's
// alignment rules. Reuse dst across frames to avoid allocating a fresh
// readback slice. The caller must have exclusive access to the mapping.
func (b *Buffer) ReadInto(ctx context.Context, offset uint64, dst []byte) error {
	if b == nil || b.impl == nil {
		return ErrReleased
	}
	return b.impl.ReadInto(ctx, offset, dst)
}
