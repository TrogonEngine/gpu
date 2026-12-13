// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package shader

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// computeWorkers returns the most goroutines a dispatch runs on, and
// minWorkerInvocations is the fewest invocations worth a goroutine of their
// own: below about that many a goroutine costs more to start than it saves.
// Tests change both.
var (
	computeWorkers       = func() int { return runtime.GOMAXPROCS(0) }
	minWorkerInvocations = uint64(256)
)

// dispatchWorkers returns how many goroutines a dispatch of groups
// workgroups of invocations each runs on: at most computeWorkers, one per
// workgroup and one per minWorkerInvocations invocations. It is 1 for a
// module whose invocations write a storage buffer whole (writeStorageBufferBack
// of a buffer whose type the module does not lay out), which would race.
func (m *Module) dispatchWorkers(groups, invocations uint64) int {
	n := uint64(computeWorkers())
	n = min(n, groups)
	if minWorkerInvocations > 0 {
		n = min(n, groups*invocations/minWorkerInvocations)
	}
	if n <= 1 || m.writesBuffersWhole() {
		return 1
	}
	return int(n)
}

// writesBuffersWhole reports whether a storage buffer variable of the module
// has no pointee type, so writeStorageBufferBack would write the whole
// buffer after every invocation.
func (m *Module) writesBuffersWhole() bool {
	for _, varID := range m.prepared().resources {
		vi := m.Variables[varID]
		if vi.StorageClass == StorageClassStorageBuffer && m.PointeeType(vi.TypeID) == nil {
			return true
		}
	}
	return false
}

// dispatchParallel runs the workgroups of a dispatch of counts workgroups of
// size invocations on workers goroutines: worker w runs workgroups w,
// w+workers, w+2*workers and so on of the dispatch order (x fastest), each
// in a workgroupRun of its own, whose invocations copy a context of the
// worker's own (its resource cache, which the first invocation fills, is
// the worker's alone). After a workgroup fails, no worker starts a
// workgroup that comes after it, and the error of the first one fails the
// dispatch.
func (m *Module) dispatchParallel(ep *EntryPoint, fn *Function, ctx *ExecutionContext, size, counts [3]uint32, workers int) error {
	total := uint64(counts[0]) * uint64(counts[1]) * uint64(counts[2])
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
		failed   atomic.Uint64 // the index of the first failing workgroup, total if none
	)
	failed.Store(total)
	for w := range workers {
		base := *ctx
		base.resolved = &resolvedResources{}
		run := m.newWorkgroupRun(ep, fn, &base, size)
		wg.Go(func() {
			for i := uint64(w); i < total && i < failed.Load(); i += uint64(workers) {
				id := [3]uint32{
					uint32(i % uint64(counts[0])),
					uint32(i / uint64(counts[0]) % uint64(counts[1])),
					uint32(i / (uint64(counts[0]) * uint64(counts[1]))),
				}
				if err := run.run(id); err != nil {
					mu.Lock()
					if i < failed.Load() {
						failed.Store(i)
						firstErr = err
					}
					mu.Unlock()
					return
				}
			}
		})
	}
	wg.Wait()
	return firstErr
}
