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
