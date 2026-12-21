//go:build !(js && wasm)

package vk

import (
	"testing"
	"unsafe"
)

// A held vkCmdPushConstants keeps its own copy of the bytes and becomes the
// call with the arguments in prototype order.
func TestCmdListPushConstants(t *testing.T) {
	var fn byte
	l := NewCmdList(&Commands{cmdPushConstants: unsafe.Pointer(&fn)})
	l.SetHold(true)
	const cb = CommandBuffer(0xCB)
	data := []byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	l.PushConstants(cb, 0x77, ShaderStageFlags(ShaderStageVertexBit), 16, data)
	l.PushConstants(cb, 0x77, ShaderStageFlags(ShaderStageVertexBit), 0, nil) // nothing to record
	data[0] = 99

	c := l.chunks[0]
	if c.n != 1 {
		t.Fatalf("list holds %d records, want 1", c.n)
	}
	call, ok := l.batchCall(&c.recs[0], c.data[:])
	if !ok || call.Fn != unsafe.Pointer(&fn) {
		t.Fatalf("record calls %p, want vkCmdPushConstants", call.Fn)
	}
	want := []uintptr{0xCB, 0x77, uintptr(ShaderStageVertexBit), 16, 12}
	for i, w := range want {
		if call.Args[i] != w {
			t.Errorf("argument %d = %#x, want %#x", i, call.Args[i], w)
		}
	}
	got := unsafe.Slice(*(**byte)(unsafe.Pointer(&call.Args[5])), 12)
	if got[0] != 1 || got[11] != 12 {
		t.Errorf("pushed bytes = %v, want the copy made when recorded", got)
	}
	for i := 6; i < len(call.Args); i++ {
		if call.Args[i] != 0 {
			t.Errorf("argument %d = %#x, want 0", i, call.Args[i])
		}
	}
	l.Discard()
}

// Without holding, the call goes to the driver at once (here a Commands
// with nothing loaded) and nothing is recorded.
func TestCmdListPushConstantsDirect(t *testing.T) {
	l := NewCmdList(&Commands{})
	l.PushConstants(1, 2, ShaderStageFlags(ShaderStageComputeBit), 0, []byte{1, 2, 3, 4})
	if l.Pending() {
		t.Fatal("a direct call was recorded")
	}
	if got := l.direct.pushData; len(got) != 4 || got[3] != 4 {
		t.Fatalf("direct copy = %v, want the pushed bytes", got)
	}
}
