//go:build !(js && wasm)

package memory

import (
	"math/rand/v2"
	"testing"
)

// BenchmarkBuddyFreeRandom fills a 64 MB block with 16384 allocations of
// 4 KB and frees them in a fixed random order, the pattern of a device
// memory block whose resources are released as the frames that used them
// complete. Only the frees are timed; one op frees all 16384.
func BenchmarkBuddyFreeRandom(b *testing.B) {
	const total, count = 64 << 20, 16384
	order := rand.New(rand.NewPCG(1, 2)).Perm(count)
	blocks := make([]BuddyBlock, count)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		allocator, err := NewBuddyAllocator(total, 256)
		if err != nil {
			b.Fatal(err)
		}
		for j := range blocks {
			if blocks[j], err = allocator.Alloc(4096); err != nil {
				b.Fatal(err)
			}
		}
		b.StartTimer()
		for _, j := range order {
			if err := allocator.Free(blocks[j]); err != nil {
				b.Fatal(err)
			}
		}
	}
}

// BenchmarkBuddyChurn keeps 1024 live allocations of mixed sizes in a 64 MB
// block and, per op, frees a random one and allocates a replacement.
func BenchmarkBuddyChurn(b *testing.B) {
	const live = 1024
	sizes := []uint64{256, 1024, 4096, 16384, 65536}
	rng := rand.New(rand.NewPCG(3, 4))
	allocator, err := NewBuddyAllocator(64<<20, 256)
	if err != nil {
		b.Fatal(err)
	}
	blocks := make([]BuddyBlock, live)
	for i := range blocks {
		if blocks[i], err = allocator.Alloc(sizes[rng.IntN(len(sizes))]); err != nil {
			b.Fatal(err)
		}
	}
	picks := make([]int, 4096)
	picked := make([]uint64, len(picks))
	for i := range picks {
		picks[i] = rng.IntN(live)
		picked[i] = sizes[rng.IntN(len(sizes))]
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		k := i % len(picks)
		j := picks[k]
		if err := allocator.Free(blocks[j]); err != nil {
			b.Fatal(err)
		}
		if blocks[j], err = allocator.Alloc(picked[k]); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkBuddyNew creates the allocator of one 64 MB device memory block
// with a 256-byte minimum allocation.
func BenchmarkBuddyNew(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := NewBuddyAllocator(64<<20, 256); err != nil {
			b.Fatal(err)
		}
	}
}
