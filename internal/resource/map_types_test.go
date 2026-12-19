//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package resource

import (
	"context"
	"testing"
	"time"

	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
)

// TestMapModeToInternal pins the public-to-core value mapping. It is
// unexported implementation detail, reachable only from inside the package,
// which is why it moves here with map_types.go (the root's public tests cover
// the same values through Buffer.Map).
func TestMapModeToInternal(t *testing.T) {
	tests := []struct {
		mode MapMode
		want core.MapModeInternal
	}{
		{MapModeRead, core.MapModeInternalRead},
		{MapModeWrite, core.MapModeInternalWrite},
		{MapMode(0), 0},
		{MapMode(3), 0},
	}
	for _, tt := range tests {
		if got := tt.mode.toInternal(); got != tt.want {
			t.Errorf("MapMode(%d).toInternal() = %v, want %v", tt.mode, got, tt.want)
		}
	}
}

// TestMapStateFromCore pins the core-to-public state mapping, including the
// Destroyed terminal state the public enum carries.
func TestMapStateFromCore(t *testing.T) {
	tests := []struct {
		state core.BufferMapState
		want  MapState
	}{
		{core.BufferMapStateIdle, MapStateUnmapped},
		{core.BufferMapStatePending, MapStatePending},
		{core.BufferMapStateMapped, MapStateMapped},
		{core.BufferMapStateDestroyed, MapStateDestroyed},
	}
	for _, tt := range tests {
		if got := mapStateFromCore(tt.state); got != tt.want {
			t.Errorf("mapStateFromCore(%v) = %v, want %v", tt.state, got, tt.want)
		}
	}
}

type mapWaitSpy struct {
	hal.Device
	index  uint64
	budget time.Duration
	done   bool
}

func (s *mapWaitSpy) TryWaitSubmission(index uint64, budget time.Duration) bool {
	s.index, s.budget = index, budget
	return s.done
}

func TestTryMapWait(t *testing.T) {
	backend := &mapWaitSpy{}
	view := &spyDeviceView{halDevice: backend}
	b := &Buffer{device: view}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if b.tryMapWait(ctx, 1) || backend.index != 0 {
		t.Fatal("wait started on canceled context")
	}
	if b.tryMapWait(context.Background(), 17) || backend.index != 17 || backend.budget != 250*time.Microsecond {
		t.Fatal("timeout must fall back after a bounded wait on the registered submission")
	}
	backend.done = true
	if !b.tryMapWait(context.Background(), 18) || backend.index != 18 {
		t.Fatal("completed submission not recognized")
	}
	view.halDevice = nil
	if b.tryMapWait(context.Background(), 19) {
		t.Fatal("unsupported backend reported completion")
	}
}
