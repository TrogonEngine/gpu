//go:build !(js && wasm)

package core

import (
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core/track"
)

type indexedBarrierBuffer struct {
	mockBuffer
	id int
}

// Register in a different order from allocation. Uniform reads in the gaps
// need no repeated barrier and must never get another buffer's transition.
func TestPassBufferBarrierIdentity(t *testing.T) {
	enc, _, d := newPassUsageTestEncoder(t)
	scope := newPassUsageScope()
	buffers := make([]*Buffer, 513)
	for i := range buffers {
		buffers[i] = NewBuffer(indexedBarrierBuffer{id: i}, d, gputypes.BufferUsageStorage|gputypes.BufferUsageUniform, 16, "buffer")
	}
	enc.mu.Lock()
	defer enc.mu.Unlock()
	guard := d.snatchLock.Read()
	defer guard.Release()
	for _, n := range []int{253, 255, 513, 3} {
		scope.clear()
		for i := n - 1; i >= 0; i-- {
			usage := track.BufferUsesStorageWrite
			if i%2 == 1 {
				usage = track.BufferUsesUniform
			}
			if err := scope.addBuffer(buffers[i], usage); err != nil {
				t.Fatal(err)
			}
		}
		enc.scopeBarriersLocked(scope, guard)
		barriers, _ := enc.scopeBarriersLocked(scope, guard)
		if len(barriers) != (n+1)/2 {
			t.Fatalf("%d buffers: got %d barriers", n, len(barriers))
		}
		for j, b := range barriers {
			if id := b.Buffer.(indexedBarrierBuffer).id; id != j*2 {
				t.Fatalf("%d buffers: barrier %d targets %d, want %d", n, j, id, j*2)
			}
		}
	}
}

func BenchmarkPassBufferBarriers(b *testing.B) {
	for _, n := range []int{4, 16, 64, 128, 256, 1024} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			enc, _, d := newPassUsageTestEncoder(b)
			scope := newPassUsageScope()
			buffers := make([]*Buffer, n)
			for i := range buffers {
				buffers[i] = NewBuffer(indexedBarrierBuffer{id: i}, d, gputypes.BufferUsageStorage, 16, "buffer")
			}
			enc.mu.Lock()
			defer enc.mu.Unlock()
			guard := d.snatchLock.Read()
			defer guard.Release()
			b.ReportAllocs()
			for b.Loop() {
				scope.clear()
				for i := range buffers {
					if err := scope.addBuffer(buffers[(i*37)%n], track.BufferUsesStorageWrite); err != nil {
						b.Fatal(err)
					}
				}
				enc.scopeBarriersLocked(scope, guard)
			}
		})
	}
}
