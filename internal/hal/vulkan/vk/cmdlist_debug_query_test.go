//go:build !(js && wasm)

package vk

import (
	"strings"
	"testing"
	"unsafe"
)

// recordLabel returns the label struct of a label record and the name in
// the data words after it, checking that the struct points at that name.
func recordLabel(t *testing.T, r *cmdRecord, data []uint64) (*DebugUtilsLabelEXT, string) {
	t.Helper()
	label := at[DebugUtilsLabelEXT](data, r.data)
	nameAt := r.data + uint32(wordsOf[DebugUtilsLabelEXT]())
	if label.PLabelName != uintptr(unsafe.Pointer(&data[nameAt])) {
		t.Fatalf("label name pointer %#x does not point at the record's name", label.PLabelName)
	}
	b := unsafe.Slice((*byte)(unsafe.Pointer(&data[nameAt])), (len(data)-int(nameAt))*8)
	n := 0
	for b[n] != 0 {
		n++
	}
	return label, string(b[:n])
}

// A held list records labels and queries in order, and each record becomes
// the driver call with its arguments: the label struct points at its name,
// kept in the record's data words.
func TestCmdListDebugLabelsAndQueries(t *testing.T) {
	var fns [5]byte
	f := func(i int) unsafe.Pointer { return unsafe.Pointer(&fns[i]) }
	cmds := &Commands{
		cmdBeginDebugUtilsLabelEXT: f(0), cmdEndDebugUtilsLabelEXT: f(1), cmdInsertDebugUtilsLabelEXT: f(2),
		cmdBeginQuery: f(3), cmdEndQuery: f(4),
	}
	if !cmds.HasDebugLabels() {
		t.Fatal("HasDebugLabels() = false with the three functions loaded")
	}
	if (&Commands{}).HasDebugLabels() {
		t.Fatal("HasDebugLabels() = true with nothing loaded")
	}
	l := NewCmdList(cmds)
	l.SetHold(true)
	const cb = CommandBuffer(0xCB)
	long := strings.Repeat("x", maxDebugLabelBytes+10)
	l.BeginDebugLabel(cb, "frame")
	l.BeginQuery(cb, 0xA0, 3, 0)
	l.InsertDebugLabel(cb, "")
	l.EndQuery(cb, 0xA0, 3)
	l.InsertDebugLabel(cb, long)
	l.EndDebugLabel(cb)

	c := l.chunks[0]
	if c.n != 6 {
		t.Fatalf("list holds %d records, want 6", c.n)
	}
	type want struct {
		fn    int
		args  []uintptr
		label string // for a label call: the name its struct points at
	}
	const P = ^uintptr(0)
	wants := []want{
		{0, []uintptr{0xCB, P}, "frame"},
		{3, []uintptr{0xCB, 0xA0, 3, 0}, ""},
		{2, []uintptr{0xCB, P}, ""},
		{4, []uintptr{0xCB, 0xA0, 3}, ""},
		{2, []uintptr{0xCB, P}, long[:maxDebugLabelBytes]},
		{1, []uintptr{0xCB}, ""},
	}
	for i, w := range wants {
		call, ok := l.batchCall(&c.recs[i], c.data[:])
		if !ok || call.Fn != f(w.fn) {
			t.Fatalf("call %d: fn %p, want %p", i, call.Fn, f(w.fn))
		}
		for j, a := range w.args {
			if a == P {
				label, name := recordLabel(t, &c.recs[i], c.data[:])
				if call.Args[j] != uintptr(unsafe.Pointer(label)) {
					t.Fatalf("call %d: label argument %#x is not the record's struct", i, call.Args[j])
				}
				if label.SType != StructureTypeDebugUtilsLabelExt {
					t.Fatalf("call %d: label sType = %d", i, label.SType)
				}
				if name != w.label {
					t.Fatalf("call %d: label %q, want %q", i, name, w.label)
				}
				continue
			}
			if call.Args[j] != a {
				t.Fatalf("call %d arg %d = %#x, want %#x", i, j, call.Args[j], a)
			}
		}
		for j := len(w.args); j < len(call.Args); j++ {
			if call.Args[j] != 0 {
				t.Fatalf("call %d arg %d = %#x, want 0", i, j, call.Args[j])
			}
		}
	}
}

// Without holding, the calls go to the driver at once and nothing is
// recorded; with nothing loaded they go nowhere.
func TestCmdListDebugLabelsDirect(t *testing.T) {
	l := NewCmdList(&Commands{})
	directName := func() string {
		d := &l.direct
		if d.label.PLabelName != uintptr(unsafe.Pointer(&d.labelName[0])) {
			t.Fatal("the direct label does not point at its name")
		}
		return strings.TrimSuffix(string(d.labelName), "\x00")
	}
	l.BeginDebugLabel(1, "direct")
	if got := directName(); got != "direct" {
		t.Fatalf("direct label = %q, want direct", got)
	}
	l.InsertDebugLabel(1, "")
	if got := directName(); got != "" {
		t.Fatalf("direct label = %q, want empty", got)
	}
	l.EndDebugLabel(1)
	l.BeginQuery(1, 2, 3, 0)
	l.EndQuery(1, 2, 3)
	if l.Pending() {
		t.Fatal("a list not holding has calls pending")
	}
}

// A label takes the struct and its name in data words.
func TestLabelWords(t *testing.T) {
	base := wordsOf[DebugUtilsLabelEXT]()
	for _, tt := range []struct {
		name string
		want int
	}{
		{"", base + 1},
		{"1234567", base + 1},
		{"12345678", base + 2},
		{strings.Repeat("x", maxDebugLabelBytes), base + 128},
	} {
		if got := labelWords(tt.name); got != tt.want {
			t.Errorf("labelWords(%d bytes) = %d, want %d", len(tt.name), got, tt.want)
		}
	}
	if labelWords(strings.Repeat("x", maxDebugLabelBytes)) > cmdChunkWords {
		t.Fatal("the longest label does not fit a chunk")
	}
}

// LoadDebugLabels asks the loader for the three label functions. Without a
// loaded vkGetInstanceProcAddr it leaves them nil.
func TestLoadDebugLabelsWithoutLoader(t *testing.T) {
	c := &Commands{}
	c.LoadDebugLabels(0)
	if c.HasDebugLabels() {
		t.Fatal("labels loaded without a loader")
	}
}
