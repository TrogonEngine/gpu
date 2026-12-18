//go:build !(js && wasm)

package memory

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"testing"
)

// TestBuddyRandomNoOverlap runs random sequences of Alloc and Free and checks
// after every step that no two live allocations overlap, that every block is
// aligned to its size and inside the region, that the free and allocated
// sizes add up to the whole region, and that freeing everything merges the
// region back into one block.
func TestBuddyRandomNoOverlap(t *testing.T) {
	configs := []struct {
		total, min uint64
	}{
		{1 << 12, 1 << 12}, // a single block: maxOrder 0
		{1 << 14, 256},
		{1 << 16, 256},
		{1 << 20, 4096},
	}
	for _, cfg := range configs {
		for seed := uint64(1); seed <= 8; seed++ {
			t.Run(fmt.Sprintf("%d_%d_seed%d", cfg.total, cfg.min, seed), func(t *testing.T) {
				runBuddyRandom(t, cfg.total, cfg.min, seed, 3000)
			})
		}
	}
}

func runBuddyRandom(t *testing.T, total, minSize, seed uint64, steps int) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, seed*7919))
	b, err := NewBuddyAllocator(total, minSize)
	if err != nil {
		t.Fatalf("NewBuddyAllocator: %v", err)
	}
	// owner[i] is 1 + the index in live of the allocation that holds the
	// i-th minimum-size block, or 0.
	owner := make([]int, total/minSize)
	var live []BuddyBlock
	maxShift := log2(total)

	release := func(i int) {
		blk := live[i]
		if err := b.Free(blk); err != nil {
			t.Fatalf("Free(%+v): %v", blk, err)
		}
		if err := b.Free(blk); !errors.Is(err, ErrDoubleFree) {
			t.Fatalf("second Free(%+v) = %v, want ErrDoubleFree", blk, err)
		}
		for c := blk.Offset / minSize; c < (blk.Offset+blk.Size)/minSize; c++ {
			owner[c] = 0
		}
		last := len(live) - 1
		if i != last {
			moved := live[last]
			live[i] = moved
			for c := moved.Offset / minSize; c < (moved.Offset+moved.Size)/minSize; c++ {
				owner[c] = i + 1
			}
		}
		live = live[:last]
	}

	for step := 0; step < steps; step++ {
		if len(live) > 0 && rng.IntN(100) < 45 {
			release(rng.IntN(len(live)))
		} else {
			// Mostly small sizes, sometimes up to the whole region, and not
			// always a power of two.
			size := uint64(1) << rng.IntN(maxShift+1)
			if rng.IntN(4) > 0 {
				size = min(size, total>>2)
			}
			size = max(1, size-rng.Uint64N(size/2+1))
			blk, err := b.Alloc(size)
			if errors.Is(err, ErrOutOfMemory) {
				continue
			}
			if err != nil {
				t.Fatalf("step %d: Alloc(%d): %v", step, size, err)
			}
			if blk.Size < size || blk.Size < minSize || !isPowerOfTwo(blk.Size) ||
				blk.Offset%blk.Size != 0 || blk.Offset+blk.Size > total {
				t.Fatalf("step %d: Alloc(%d) = %+v", step, size, blk)
			}
			for c := blk.Offset / minSize; c < (blk.Offset+blk.Size)/minSize; c++ {
				if owner[c] != 0 {
					t.Fatalf("step %d: %+v overlaps live %+v", step, blk, live[owner[c]-1])
				}
				owner[c] = len(live) + 1
			}
			live = append(live, blk)
		}
		checkBuddyAccounting(t, b, live)
	}

	for len(live) > 0 {
		release(rng.IntN(len(live)))
	}
	checkBuddyAccounting(t, b, live)
	// Everything merged back: the whole region is one free block.
	whole, err := b.Alloc(total)
	if err != nil {
		t.Fatalf("Alloc(whole region) after freeing everything: %v", err)
	}
	if err := b.Free(whole); err != nil {
		t.Fatalf("Free(whole region): %v", err)
	}
	if b.freeCount[b.maxOrder] != 1 {
		t.Fatalf("free blocks at the top order = %d, want 1", b.freeCount[b.maxOrder])
	}
	for order := 0; order < b.maxOrder; order++ {
		if b.freeCount[order] != 0 {
			t.Fatalf("free blocks at order %d = %d, want 0", order, b.freeCount[order])
		}
	}
}

// checkBuddyAccounting checks the allocator's statistics against the live
// allocations, and that the free blocks and the live blocks cover the whole
// region exactly once.
func checkBuddyAccounting(t *testing.T, b *BuddyAllocator, live []BuddyBlock) {
	t.Helper()
	var used uint64
	for _, blk := range live {
		used += blk.Size
	}
	stats := b.Stats()
	if stats.AllocatedSize != used || stats.AllocationCount != uint64(len(live)) {
		t.Fatalf("stats = %+v, want %d bytes in %d allocations", stats, used, len(live))
	}
	var free uint64
	for order, count := range b.freeCount {
		free += uint64(count) * (b.minBlockSize << order)
	}
	if free+used != b.totalSize {
		t.Fatalf("free %d + allocated %d != total %d", free, used, b.totalSize)
	}
	// Every free block has an entry in its free list.
	for order, list := range b.freeLists {
		listed := make(map[uint64]bool, len(list))
		for _, offset := range list {
			word, mask := b.bit(order, offset)
			if b.free[word]&mask != 0 {
				listed[offset] = true
			}
		}
		if len(listed) != b.freeCount[order] {
			t.Fatalf("order %d: %d free blocks listed, free count %d", order, len(listed), b.freeCount[order])
		}
		// Merges leave stale entries behind and pushes compact the list,
		// so its length stays within twice the blocks of the order.
		if blocks := int(b.totalSize / (b.minBlockSize << order)); len(list) > 2*blocks+17 {
			t.Fatalf("order %d: free list has %d entries for %d blocks", order, len(list), blocks)
		}
	}
}

// TestBuddyFreeRejectsForgedBlocks checks that Free refuses a block whose
// offset or order does not match a live allocation, instead of panicking.
func TestBuddyFreeRejectsForgedBlocks(t *testing.T) {
	b, err := NewBuddyAllocator(1<<16, 256)
	if err != nil {
		t.Fatal(err)
	}
	blk, err := b.Alloc(1024)
	if err != nil {
		t.Fatal(err)
	}
	forged := []BuddyBlock{
		{Offset: blk.Offset, Size: blk.Size, order: blk.order + 1},
		{Offset: blk.Offset, Size: blk.Size, order: blk.order - 1},
		{Offset: blk.Offset, Size: blk.Size, order: -1},
		{Offset: blk.Offset, Size: blk.Size, order: 99},
		{Offset: blk.Offset + 256, Size: blk.Size, order: blk.order},
		{Offset: 1 << 16, Size: blk.Size, order: blk.order},
		{Offset: 1 << 40, Size: blk.Size, order: 0},
	}
	for _, f := range forged {
		if err := b.Free(f); !errors.Is(err, ErrDoubleFree) {
			t.Errorf("Free(%+v) = %v, want ErrDoubleFree", f, err)
		}
	}
	if err := b.Free(blk); err != nil {
		t.Fatalf("Free(%+v): %v", blk, err)
	}
}
