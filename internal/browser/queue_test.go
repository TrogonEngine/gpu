//go:build js && wasm

package browser

import (
	"bytes"
	"syscall/js"
	"testing"
)

func TestWriteBufferReusesBoundedStaging(t *testing.T) {
	var array js.Value
	var want []byte
	write := js.FuncOf(func(_ js.Value, args []js.Value) any {
		array = args[2]
		if args[1].Int() != 16 || args[3].Int() != 0 || args[4].Int() != len(want) {
			t.Errorf("wrong write range for %d bytes", len(want))
		}
		got := make([]byte, len(want))
		if js.CopyBytesToGo(got, array) != len(want) || !bytes.Equal(got, want) {
			t.Errorf("wrong contents for %d bytes", len(want))
		}
		return nil
	})
	defer write.Release()
	q := &Queue{fnWriteBuffer: write.Value}
	send := func(n int, fill byte) js.Value {
		want = bytes.Repeat([]byte{fill}, n)
		q.WriteBuffer(js.Undefined(), 16, want)
		return array
	}
	first := send(12, 1)
	if !first.Equal(send(16, 2)) || !first.Equal(send(4, 3)) {
		t.Fatal("expected reuse within the rounded capacity")
	}
	grown := send(32, 4)
	if first.Equal(grown) {
		t.Fatal("expected a larger staging array")
	}
	send(0, 0)
	send(maxUploadBytes+4, 5)
	if !grown.Equal(send(8, 6)) {
		t.Fatal("one-off uploads replaced the retained staging array")
	}
}

func TestWriteBufferNestedUpload(t *testing.T) {
	q := &Queue{}
	write := js.FuncOf(func(_ js.Value, args []js.Value) any {
		if args[1].Int() == 0 {
			q.WriteBuffer(js.Undefined(), 4, []byte{5, 6, 7, 8})
			if args[2].Index(0).Int() != 1 {
				t.Error("nested write overwrote the active upload")
			}
		}
		return nil
	})
	defer write.Release()
	q.fnWriteBuffer = write.Value
	q.WriteBuffer(js.Undefined(), 0, []byte{1, 2, 3, 4})
}

func TestQueueSubmissionOrder(t *testing.T) {
	type fence struct{ resolve, reject js.Value }
	var pending []fence
	submits := 0
	submit := js.FuncOf(func(js.Value, []js.Value) any {
		submits++
		return nil
	})
	defer submit.Release()
	executor := js.FuncOf(func(_ js.Value, args []js.Value) any {
		pending = append(pending, fence{args[0], args[1]})
		return nil
	})
	defer executor.Release()
	promise := js.Global().Get("Promise")
	done := js.FuncOf(func(js.Value, []js.Value) any {
		return promise.New(executor)
	})
	defer done.Release()
	ref := js.Global().Get("Object").New()
	ref.Set("submit", submit)
	ref.Set("onSubmittedWorkDone", done)
	q := NewQueue(ref)
	for i := uint64(1); i <= 3; i++ {
		idx, err := q.Submit(nil)
		if err != nil || idx != i || q.LastSubmissionIndex() != i || q.Poll() != 0 {
			t.Fatalf("submit %d returned %d, %v, poll %d", i, idx, err, q.Poll())
		}
	}
	if submits != 3 || len(pending) != 3 {
		t.Fatalf("submits %d, fences %d", submits, len(pending))
	}
	flush := func() {
		if _, err := AwaitPromise(promise.Call("resolve")); err != nil {
			t.Fatal(err)
		}
	}
	pending[1].resolve.Invoke()
	flush()
	if q.Poll() != 2 {
		t.Fatal("second submission did not complete")
	}
	pending[0].resolve.Invoke()
	pending[2].reject.Invoke("failed")
	flush()
	if q.Poll() != 2 {
		t.Fatal("delayed or rejected fence changed completed index")
	}
}

func TestQueueWaitIdle(t *testing.T) {
	promise := js.Global().Get("Promise")
	fail := true
	done := js.FuncOf(func(js.Value, []js.Value) any {
		if fail {
			return promise.Call("reject", "device lost")
		}
		return promise.Call("resolve")
	})
	defer done.Release()
	q := &Queue{fnDone: done.Value}
	q.submitted.Store(42)
	if err := q.WaitIdle(); err == nil || q.Poll() != 0 {
		t.Fatalf("failed barrier: %v, completed %d", err, q.Poll())
	}
	fail = false
	if err := q.WaitIdle(); err != nil || q.Poll() != 42 {
		t.Fatalf("successful barrier: %v, completed %d", err, q.Poll())
	}
	var nested func(int) bool
	nested = func(n int) bool {
		if n == 0 {
			return q.WaitIdle() != nil
		}
		return nested(n - 1)
	}
	cb := js.FuncOf(func(js.Value, []js.Value) any { return nested(70) })
	defer cb.Release()
	if !cb.Invoke().Bool() {
		t.Fatal("direct JS callback unexpectedly blocked on a promise")
	}
}
