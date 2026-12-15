//go:build rust

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"errors"
	"fmt"
	"testing"

	rwgpu "github.com/go-webgpu/webgpu/wgpu"
)

func TestAcquireErrorNamesTheTimeout(t *testing.T) {
	timeout := fmt.Errorf("wgpu: %w", rwgpu.ErrSurfaceTimeout)
	if err := acquireError(timeout); !errors.Is(err, ErrTimeout) || !errors.Is(err, rwgpu.ErrSurfaceTimeout) {
		t.Errorf("acquireError(%v) = %v, want it to match ErrTimeout and the binding's error", timeout, err)
	}
	for _, other := range []error{rwgpu.ErrSurfaceLost, rwgpu.ErrSurfaceNeedsReconfigure} {
		if err := acquireError(other); errors.Is(err, ErrTimeout) || !errors.Is(err, other) {
			t.Errorf("acquireError(%v) = %v, want it unchanged", other, err)
		}
	}
}
