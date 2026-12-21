//go:build !(js && wasm)

package core

import (
	"sync"
)

// DeferredDestroy represents a resource destruction that is deferred until the
// GPU completes the submission that was active when the resource was released.
type DeferredDestroy struct {
	submissionIndex uint64       // GPU submission that must complete before destroy
	task            DeferredTask // HAL destroy callback
	label           string       // debug label for logging
}

// DeferredTask is work DeferTask defers: a destruction or a recycling. Unlike
// the closure Defer takes, a pooled object can carry it, so work deferred on
// every submission need not allocate.
type DeferredTask interface {
	Run()
}

// deferredFunc is the DeferredTask of a function.
type deferredFunc func()

// Run calls f.
func (f deferredFunc) Run() { f() }

// TrackedSubmission holds Clone'd ResourceRefs associated with a GPU submission.
// When the GPU completes this submission (index <= completedIndex), all refs
// are Drop()'d, decrementing their reference counts and potentially triggering
// destruction when no other owners remain.
//
// This is the Phase 2 per-command-buffer tracking mechanism: resources are
// Clone'd when used during encoding, transferred here on Submit, and Drop'd
// when the GPU finishes.
type TrackedSubmission struct {
	index uint64
	refs  []*ResourceRef
}

// DestroyQueue tracks in-flight GPU submissions and defers resource destruction
// until GPU completion. This prevents use-after-free when the application
// releases a resource while the GPU is still using it in a submitted command.
//
// Matches Rust wgpu-core's LifetimeTracker pattern where resource Drop only
// fires after triage_submissions confirms the fence has passed.
//
// Usage:
//  1. On resource Release(): call Defer(lastSubmissionIndex, destroyFn)
//  2. On Queue.Submit(): call Triage(PollCompleted()) to destroy completed resources
//  3. On Device.Release(): call FlushAll() to destroy everything
//
// Phase 2 adds TrackSubmission() for per-command-buffer resource tracking:
//
//	On Queue.Submit(): call TrackSubmission(subIdx, refs) with Clone'd refs
//	On Triage(): completed submissions' refs are Drop()'d
//
// Thread-safe for concurrent use.
type DestroyQueue struct {
	mu      sync.Mutex
	pending []DeferredDestroy
	tracked []TrackedSubmission

	// completed is the highest submission index a Triage has seen complete.
	// A destruction deferred to a submission at or below it has nothing to
	// wait for, so Defer runs it at once instead of queueing it until the
	// next Submit or Poll.
	completed uint64
	// closed is set by FlushAll, at device teardown: from then on Defer only
	// queues, since the HAL device may be gone.
	closed bool
	// running counts the destructions Defer is running at once; FlushAll
	// waits for them before the device is destroyed.
	running sync.WaitGroup
	// ranAtOnce counts the destructions Defer ran at once (DeferredCount).
	ranAtOnce int
}

// NewDestroyQueue creates a new DestroyQueue.
func NewDestroyQueue() *DestroyQueue {
	return &DestroyQueue{}
}

// Defer schedules a resource for destruction after the GPU completes the
// submission identified by index. The destroyFn callback (typically calling
// halDevice.DestroyBuffer, DestroyTexture, etc.) will be invoked by a future
// Triage() call once completedIndex >= index.
//
// Parameters:
//   - index: the submission index that must complete before destruction
//   - label: debug label for the resource (for logging)
//   - fn: callback that performs the actual HAL destruction
//
// When the GPU is already known to have completed submission index, fn runs
// at once, on the caller's goroutine and outside the queue's lock, as Rust
// wgpu-core destroys a resource no submission in flight uses when it drops.
func (q *DestroyQueue) Defer(index uint64, label string, fn func()) {
	q.DeferTask(index, label, deferredFunc(fn))
}

// DeferTask is Defer for a DeferredTask: task.Run is called once the GPU has
// completed submission index.
func (q *DestroyQueue) DeferTask(index uint64, label string, task DeferredTask) {
	q.mu.Lock()
	if !q.closed && index <= q.completed {
		q.running.Add(1)
		q.ranAtOnce++
		q.mu.Unlock()
		defer q.running.Done()
		task.Run()
		return
	}
	defer q.mu.Unlock()
	q.pending = append(q.pending, DeferredDestroy{
		submissionIndex: index,
		task:            task,
		label:           label,
	})
}

// TrackSubmission associates Clone'd ResourceRefs with a GPU submission.
// When Triage() confirms the submission has completed, all refs are Drop()'d.
//
// This is the Phase 2 per-command-buffer tracking entry point. Called by
// Queue.Submit() after HAL submit succeeds.
//
// Parameters:
//   - index: the submission index from HAL Queue.Submit()
//   - refs: Clone'd ResourceRef pointers from command encoding. The queue
//     takes the slice over: once it drops the refs it may recycle the slice
//     (RecycleRefList), so the caller must not use it again.
func (q *DestroyQueue) TrackSubmission(index uint64, refs []*ResourceRef) {
	if len(refs) == 0 {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	q.tracked = append(q.tracked, TrackedSubmission{index: index, refs: refs})
}

// Triage checks which deferred destructions can now proceed because their
// associated GPU submissions have completed (submissionIndex <= completedIndex).
// Resources whose submissions are still in-flight are retained.
//
// Also Drop()'s ResourceRefs from completed TrackedSubmissions (Phase 2).
//
// Callbacks and ref Drop()'s are executed OUTSIDE the mutex to prevent deadlocks
// when an onZero callback re-enters the DestroyQueue (ADR-056: ref.Drop() ->
// onZero -> dq.Defer() must not deadlock with Triage holding the lock).
//
// This should be called after each Queue.Submit() with the result of
// hal.Queue.PollCompleted().
func (q *DestroyQueue) Triage(completedIndex uint64) {
	// Collect completed items under the lock; execute callbacks outside. A
	// submission usually completes a few destroys and one ref list, so both
	// start in stack arrays.
	var destroyBuf [8]DeferredTask
	var refsBuf [4][]*ResourceRef
	completedDestroys := destroyBuf[:0]
	completedRefs := refsBuf[:0]

	q.mu.Lock()

	if completedIndex > q.completed {
		q.completed = completedIndex
	}

	// Triage deferred destroys (Phase 1).
	n := 0
	for i := range q.pending {
		if q.pending[i].submissionIndex <= completedIndex {
			completedDestroys = append(completedDestroys, q.pending[i].task)
		} else {
			q.pending[n] = q.pending[i]
			n++
		}
	}
	// Clear references in the tail to avoid retaining destroy closures.
	for i := n; i < len(q.pending); i++ {
		q.pending[i] = DeferredDestroy{}
	}
	q.pending = q.pending[:n]

	// Triage tracked submissions (Phase 2).
	tn := 0
	for i := range q.tracked {
		if q.tracked[i].index <= completedIndex {
			completedRefs = append(completedRefs, q.tracked[i].refs)
		} else {
			q.tracked[tn] = q.tracked[i]
			tn++
		}
	}
	for i := tn; i < len(q.tracked); i++ {
		q.tracked[i] = TrackedSubmission{}
	}
	q.tracked = q.tracked[:tn]

	q.mu.Unlock()

	// Execute Phase 1 destroy callbacks outside the lock.
	for _, task := range completedDestroys {
		task.Run()
	}

	// Drop Phase 2 refs outside the lock, then recycle their lists.
	// onZero callbacks may call q.Defer() — safe because the lock is released.
	for _, refs := range completedRefs {
		for _, ref := range refs {
			ref.Drop()
		}
		RecycleRefList(refs)
	}
}

// FlushAll destroys all pending resources regardless of GPU completion status.
// Called during device shutdown when all GPU work is (or should be) complete.
// Also Drop()'s all tracked submission refs (Phase 2).
//
// Callbacks and ref Drop()'s are executed outside the mutex to prevent deadlocks
// when an onZero callback re-enters the DestroyQueue (ADR-056).
//
// It repeats until the queue is empty: a destroy or a dropped ref can defer
// the destruction of what it held (a bind group its views and samplers, a
// view its texture), and those must run before the device is destroyed too.
// Each resource is destroyed once, so the chain is finite.
func (q *DestroyQueue) FlushAll() {
	// From now on Defer queues, and the destructions it is running at once
	// finish before the queue is flushed.
	q.mu.Lock()
	q.closed = true
	q.mu.Unlock()
	q.running.Wait()

	for {
		q.mu.Lock()

		// Take ownership of slices and clear under the lock.
		destroys := q.pending
		tracked := q.tracked
		q.pending = nil
		q.tracked = nil

		q.mu.Unlock()

		if len(destroys) == 0 && len(tracked) == 0 {
			return
		}

		// Execute Phase 1 destroy callbacks outside the lock.
		for i := range destroys {
			destroys[i].task.Run()
		}

		// Drop Phase 2 refs outside the lock.
		for i := range tracked {
			for _, ref := range tracked[i].refs {
				ref.Drop()
			}
			RecycleRefList(tracked[i].refs)
		}
	}
}

// Len returns the number of pending deferred destructions. For testing only.
func (q *DestroyQueue) Len() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.pending)
}

// DeferredCount returns the number of destructions Defer was given that are
// pending or that it ran at once, so a test can see that a release reached
// the queue whether or not the device was idle. For testing only.
func (q *DestroyQueue) DeferredCount() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.pending) + q.ranAtOnce
}

// TrackedLen returns the number of tracked submissions. For testing only.
func (q *DestroyQueue) TrackedLen() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.tracked)
}

// Ref lists carry a command buffer's tracked references from encoding
// (CommandEncoder.TrackRef) through Submit to the DestroyQueue, which drops
// them once the GPU completes the submission. An encoder records every frame,
// so the lists are recycled rather than allocated per encoder: NewRefList
// hands out a list a completed submission gave back through RecycleRefList.
const (
	// refListCap is the capacity of a new ref list, enough for a typical
	// frame's references without growing.
	refListCap = 64
	// maxRefListCap bounds the capacity of a recycled list, so one unusually
	// large frame does not keep its list alive for good.
	maxRefListCap = 4096
	// maxFreeRefLists bounds how many lists the free list keeps.
	maxFreeRefLists = 64
)

var refLists struct {
	mu   sync.Mutex
	free [][]*ResourceRef
}

// NewRefList returns an empty list for an encoder's tracked references,
// reusing a recycled one when there is one.
func NewRefList() []*ResourceRef {
	refLists.mu.Lock()
	if n := len(refLists.free); n > 0 {
		refs := refLists.free[n-1]
		refLists.free[n-1] = nil
		refLists.free = refLists.free[:n-1]
		refLists.mu.Unlock()
		return refs
	}
	refLists.mu.Unlock()
	return make([]*ResourceRef, 0, refListCap)
}

// RecycleRefList gives a ref list back for reuse once its references have
// been dropped or handed on and nothing reads the list again. Lists of
// another size than NewRefList hands out are left to the garbage collector.
func RecycleRefList(refs []*ResourceRef) {
	if cap(refs) < refListCap || cap(refs) > maxRefListCap {
		return
	}
	// Clear the whole backing array so a pooled list pins no resource.
	clear(refs[:cap(refs)])
	refLists.mu.Lock()
	if len(refLists.free) < maxFreeRefLists {
		refLists.free = append(refLists.free, refs[:0])
	}
	refLists.mu.Unlock()
}
