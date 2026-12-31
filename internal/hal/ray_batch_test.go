//go:build !(js && wasm)

package hal

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
	"unsafe"
)

func TestRayBatchBufferLayout(t *testing.T) {
	if len(RayInputBytes(nil)) != 0 || len((BufferMapping{}).CopyRayHits(0)) != 0 {
		t.Fatal("empty batch produced records")
	}
	rays := [][8]float32{{}, {1, 2, 3, 0, 0, 0, -1, 4}, {5, 6, 7, 0, 0, 1, 0, 8}}
	data := RayInputBytes(rays[1:])
	if len(data) != 64 || binary.NativeEndian.Uint32(data) != math.Float32bits(1) ||
		binary.NativeEndian.Uint32(data[60:]) != math.Float32bits(8) {
		t.Fatal("expected two contiguous float4 pairs")
	}
	mapped := [][4]uint32{{1, 2, 3, 4}, {5, 6, 7, 8}}
	m := BufferMapping{Ptr: unsafe.Pointer(&mapped[0])}
	hits := m.CopyRayHits(2)
	if RayHitBytes != 16 || !slices.Equal(hits, mapped) {
		t.Fatalf("unexpected uint4 readback: %v", hits)
	}
	clear(mapped)
	if hits[1][3] != 8 {
		t.Fatal("result still aliases mapped memory")
	}
}
