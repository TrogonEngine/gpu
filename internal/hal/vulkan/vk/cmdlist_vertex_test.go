//go:build !(js && wasm)

package vk

import (
	"testing"
	"unsafe"
)

func TestCmdListVertexPair(t *testing.T) {
	var fn byte
	l := NewCmdList(&Commands{cmdBindVertexBuffers: unsafe.Pointer(&fn)})
	l.SetHold(true)
	l.BindVertexBuffer(4, 2, 5, 1<<35)
	l.BindVertexBuffer(4, 3, 7, 1<<34)
	l.BindVertexBuffer(4, 4, 9, 64)
	c := l.chunks[0]
	b := l.prepareBatch()
	ptr := func(i int) uintptr { return uintptr(unsafe.Pointer(&c.data[i])) }
	if !pairVertexBindings {
		if len(b) != 3 || c.used != 6 || [6]uint64(c.data[:6]) != [6]uint64{5, 1 << 35, 7, 1 << 34, 9, 64} {
			t.Fatal("default mode must preserve each vertex binding", b)
		}
		for i := range b {
			if b[i].Args != [8]uintptr{4, uintptr(2 + i), 1, ptr(2 * i), ptr(2*i + 1)} {
				t.Fatal("wrong single binding", b[i])
			}
		}
		return
	}
	if len(b) != 2 || c.used != 6 || [6]uint64(c.data[:6]) != [6]uint64{5, 7, 1 << 35, 1 << 34, 9, 64} {
		t.Fatalf("unexpected vertex batch with %d records, %d words, %v", len(b), c.used, c.data[:6])
	}
	if b[0].Args != [8]uintptr{4, 2, 2, ptr(0), ptr(2)} || b[1].Args != [8]uintptr{4, 4, 1, ptr(4), ptr(5)} {
		t.Fatal("wrong slot count or offset argument", b)
	}
	l.Discard()
	l.BindVertexBuffer(4, 3, 11, 128)
	if b = l.prepareBatch(); len(b) != 1 || b[0].Args != [8]uintptr{4, 3, 1, ptr(0), ptr(1)} || c.data[1] != 128 {
		t.Fatal("pair survived discard", b)
	}
}

func TestCmdListVertexPairBoundaries(t *testing.T) {
	for _, tc := range []struct {
		name string
		cb   CommandBuffer
		slot uint32
		draw bool
	}{
		{"different buffer", 2, 2, false},
		{"gap", 1, 3, false},
		{"same slot", 1, 1, false},
		{"reverse", 1, 0, false},
		{"intervening draw", 1, 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := NewCmdList(nil)
			l.SetHold(true)
			l.BindVertexBuffer(1, 1, 11, 64)
			want := 2
			if tc.draw {
				l.Draw(1, 3, 1, 0, 0)
				want++
			}
			l.BindVertexBuffer(tc.cb, tc.slot, 12, 128)
			c := l.chunks[0]
			if c.n != want || c.data[1] != 64 || (pairVertexBindings && (c.recs[0].args[1] != 1 || c.recs[want-1].args[1] != 1)) {
				t.Fatalf("combined across boundary, records %d", c.n)
			}
		})
	}
	l := NewCmdList(nil)
	l.SetHold(true)
	l.record(opBindDescriptorSet, 1, cmdChunkWords-2)
	l.BindVertexBuffer(1, 0, 11, 64)
	l.BindVertexBuffer(1, 1, 12, 128)
	if l.Chunks() != 2 || l.chunks[0].used != cmdChunkWords || l.chunks[1].used != 2 {
		t.Fatal("pair crossed a full data chunk")
	}
}
