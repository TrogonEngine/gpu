//go:build js && wasm

package browser

import (
	"errors"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall/js"
)

// Queue wraps a browser GPUQueue with pre-bound submission and write methods.
//
// Pre-binding JS methods at construction time avoids repeated property lookups
// on every submit/write call. Matches Rust wgpu WebQueue.
type Queue struct {
	// ref_ is the GPUQueue JavaScript object.
	ref_ js.Value

	// Pre-bound methods for submission and data transfer.
	fnSubmit             js.Value
	fnDone               js.Value
	submitted, completed atomic.Uint64
	fnWriteBuffer        js.Value
	fnWriteTexture       js.Value

	uploadMu sync.Mutex
	upload   uploadBuffer
}

// NewQueue constructs a Queue from a GPUQueue js.Value.
// Pre-binds submit, writeBuffer, and writeTexture methods.
func NewQueue(ref js.Value) *Queue {
	return &Queue{
		ref_:           ref,
		fnSubmit:       bindMethod(ref, "submit"),
		fnDone:         bindMethod(ref, "onSubmittedWorkDone"),
		fnWriteBuffer:  bindMethod(ref, "writeBuffer"),
		fnWriteTexture: bindMethod(ref, "writeTexture"),
	}
}

// Ref returns the underlying GPUQueue js.Value.
func (q *Queue) Ref() js.Value {
	return q.ref_
}

// Submit submits an array of GPUCommandBuffer js.Values for execution.
// Rust wgpu collects command buffers into a js_sys::Array and calls queue.submit(&array).
func (q *Queue) Submit(commandBuffers []js.Value) (uint64, error) {
	if q.fnDone.Type() != js.TypeFunction {
		return 0, errNoQueueCompletion
	}
	arr := js.Global().Get("Array").New(len(commandBuffers))
	for i, cb := range commandBuffers {
		arr.SetIndex(i, cb)
	}
	q.fnSubmit.Invoke(arr)
	idx := q.submitted.Add(1)

	// The browser snapshots all preceding submissions at this call. The
	// promise callbacks never wait or hold a lock across a JS boundary.
	var done, failed js.Func
	release := func() {
		done.Release()
		failed.Release()
	}
	done = js.FuncOf(func(js.Value, []js.Value) any {
		q.markComplete(idx)
		release()
		return nil
	})
	failed = js.FuncOf(func(js.Value, []js.Value) any {
		// A rejected fence is not proof of completion. WaitIdle requests a
		// fresh barrier and propagates device errors to a blocking caller.
		release()
		return nil
	})
	q.fnDone.Invoke().Call("then", done, failed)
	return idx, nil
}

var errNoQueueCompletion = errors.New("webgpu: onSubmittedWorkDone unavailable")

func (q *Queue) markComplete(idx uint64) {
	for {
		prev := q.completed.Load()
		if prev >= idx || q.completed.CompareAndSwap(prev, idx) {
			return
		}
	}
}

// Poll returns the latest submission known to have completed.
func (q *Queue) Poll() uint64 { return q.completed.Load() }

// LastSubmissionIndex returns the latest submitted work, including pending work.
func (q *Queue) LastSubmissionIndex() uint64 { return q.submitted.Load() }

// WaitIdle includes writes issued since the last Submit, so always ask the
// browser for a fresh barrier. A direct js.FuncOf handler cannot yield to
// the event loop. Refuse that wait instead of freezing the page.
func (q *Queue) WaitIdle() error {
	if q.fnDone.Type() != js.TypeFunction {
		return errNoQueueCompletion
	}
	// syscall/js has no exported callback-context query. Only the goroutine
	// executing handleEvent itself prevents the event loop from resuming.
	var local [32]uintptr
	pcs := local[:]
	n := runtime.Callers(2, pcs)
	for n == len(pcs) {
		pcs = make([]uintptr, len(pcs)*2)
		n = runtime.Callers(2, pcs)
	}
	frames := runtime.CallersFrames(pcs[:n])
	for {
		f, more := frames.Next()
		if f.Function == "syscall/js.handleEvent" {
			return errors.New("webgpu: run WaitIdle outside a synchronous JS callback")
		}
		if !more {
			break
		}
	}
	idx := q.submitted.Load()
	if _, err := AwaitPromise(q.fnDone.Invoke()); err != nil {
		return err
	}
	q.markComplete(idx)
	return nil
}

// Keep one staging array per queue. Large one-off mesh uploads should not
// determine the retained size for every subsequent frame.
const maxUploadBytes = 4 << 20

type uploadBuffer struct {
	array js.Value
	size  int
}

func (q *Queue) takeUpload(n int) uploadBuffer {
	q.uploadMu.Lock()
	b := q.upload
	q.upload = uploadBuffer{}
	q.uploadMu.Unlock()
	if b.size < n {
		size := 1 << bits.Len(uint(n-1))
		b = uploadBuffer{js.Global().Get("Uint8Array").New(size), size}
	}
	return b
}

func (q *Queue) putUpload(b uploadBuffer) {
	q.uploadMu.Lock()
	if b.size > q.upload.size {
		q.upload = b
	}
	q.uploadMu.Unlock()
}

// WriteBuffer writes Go byte data to a GPU buffer. WebGPU snapshots the
// specified range during writeBuffer, so the array can be reused on return.
// Keep it checked out across both the copy and the call, without holding a
// mutex while calling into JavaScript.
func (q *Queue) WriteBuffer(buffer js.Value, bufferOffset uint64, data []byte) {
	var jsArray js.Value
	if n := len(data); n > 0 && n <= maxUploadBytes {
		b := q.takeUpload(n)
		defer q.putUpload(b)
		jsArray = b.array
	} else {
		jsArray = js.Global().Get("Uint8Array").New(n)
	}
	js.CopyBytesToJS(jsArray, data)
	q.fnWriteBuffer.Invoke(
		buffer,
		float64(bufferOffset),
		jsArray,
		0,
		len(data),
	)
}

// WriteTexture writes Go byte data to a GPU texture.
//
// destination = GPUTexelCopyTextureInfo, dataLayout = GPUTexelCopyBufferLayout,
// size = GPUExtent3DDict.
//
// Rust wgpu creates a Uint8Array from the data, passes .buffer() (ArrayBuffer) to
// writeTexture. We use js.CopyBytesToJS for the Go→JS transfer.
func (q *Queue) WriteTexture(destination js.Value, data []byte, dataLayout js.Value, size js.Value) {
	jsArray := js.Global().Get("Uint8Array").New(len(data))
	js.CopyBytesToJS(jsArray, data)
	q.fnWriteTexture.Invoke(destination, jsArray, dataLayout, size)
}
