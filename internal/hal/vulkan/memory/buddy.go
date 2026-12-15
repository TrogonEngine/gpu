//go:build !(js && wasm)

package memory

import (
	"errors"
	"math/bits"
	"sync"
)

// BuddyAllocator implements the buddy memory allocation algorithm.
//
// The allocator manages a contiguous region of memory by dividing it
// into power-of-2 sized blocks. When allocating, blocks are split
// recursively until the smallest fitting size is found. When freeing,
// adjacent "buddy" blocks are merged back together.
//
// Time complexity: O(log n) for both allocation and deallocation
// (amortized: stale free-list entries are dropped lazily).
// Space overhead: 4 bits per minimum-size block for the free and allocated
// bitsets, plus the free lists.
//
// Thread-safe: all public methods are protected by a mutex.
// PERF-BUDDY-001: replaced maps with slices for O(1) push/pop free list
// operations and added mutex for concurrent safety.
type BuddyAllocator struct {
	mu sync.Mutex

	// totalSize is the total managed memory size (must be power of 2).
	totalSize uint64

	// minBlockSize is the smallest allocatable unit (must be power of 2).
	// Typical value: 256 bytes (Vulkan alignment requirement).
	minBlockSize uint64

	// minShift is log2(minBlockSize).
	minShift uint

	// maxOrder is log2(totalSize / minBlockSize).
	// Order 0 = minBlockSize, order maxOrder = totalSize.
	maxOrder int

	// freeLists holds candidate free blocks for each order: freeLists[i]
	// holds offsets of blocks of size minBlockSize << i. The free bits are
	// authoritative; an entry whose free bit is clear is stale (its block
	// was merged into its parent) and is dropped when it is popped
	// (lazy removal), so a merge never searches a list.
	freeLists [][]uint64

	// freeCount is the number of free blocks of each order, which bounds
	// the stale entries a free list may hold before it is compacted.
	freeCount []int

	// free and allocated are per-order bitsets with one bit per block of
	// that order: order i's bits start at word base[i] of each bitset, and
	// the bit of a block is its offset / (minBlockSize << i). A block is
	// free when its free bit is set and is a live allocation when its
	// allocated bit is set. Together they take 4 bits per minimum-size
	// block.
	free      []uint64
	allocated []uint64
	base      []int

	// stats tracks allocation statistics.
	stats BuddyStats
}

// BuddyStats contains allocator statistics.
type BuddyStats struct {
	TotalSize       uint64 // Total managed memory
	AllocatedSize   uint64 // Currently allocated
	AllocationCount uint64 // Number of active allocations
	PeakAllocated   uint64 // Peak allocated size
	TotalAllocated  uint64 // Cumulative allocated (for throughput)
	TotalFreed      uint64 // Cumulative freed
	SplitCount      uint64 // Number of block splits
	MergeCount      uint64 // Number of block merges
}

// BuddyBlock represents an allocated memory block.
type BuddyBlock struct {
	Offset uint64 // Offset within the managed region
	Size   uint64 // Actual size (power of 2, >= requested)
	order  int    // Internal: block order for deallocation
}

var (
	// ErrOutOfMemory indicates no suitable block is available.
	ErrOutOfMemory = errors.New("buddy: out of memory")

	// ErrInvalidSize indicates the requested size is invalid.
	ErrInvalidSize = errors.New("buddy: invalid size (zero or too large)")

	// ErrDoubleFree indicates an attempt to free an unallocated block.
	ErrDoubleFree = errors.New("buddy: double free or invalid block")

	// ErrInvalidConfig indicates invalid allocator configuration.
	ErrInvalidConfig = errors.New("buddy: invalid configuration")
)

// NewBuddyAllocator creates a new buddy allocator.
//
// Parameters:
//   - totalSize: Total memory to manage (must be power of 2)
//   - minBlockSize: Smallest allocatable unit (must be power of 2, <= totalSize)
//
// Returns error if parameters are invalid.
func NewBuddyAllocator(totalSize, minBlockSize uint64) (*BuddyAllocator, error) {
	// Validate parameters
	if totalSize == 0 || !isPowerOfTwo(totalSize) {
		return nil, ErrInvalidConfig
	}
	if minBlockSize == 0 || !isPowerOfTwo(minBlockSize) {
		return nil, ErrInvalidConfig
	}
	if minBlockSize > totalSize {
		return nil, ErrInvalidConfig
	}

	maxOrder := log2(totalSize / minBlockSize)

	// Order i has totalSize / (minBlockSize << i) blocks; each order's bits
	// start on a word boundary.
	base := make([]int, maxOrder+1)
	words := 0
	for order := 0; order <= maxOrder; order++ {
		base[order] = words
		blocks := (totalSize / minBlockSize) >> order
		words += int((blocks + 63) / 64)
	}

	b := &BuddyAllocator{
		totalSize:    totalSize,
		minBlockSize: minBlockSize,
		minShift:     uint(log2(minBlockSize)),
		maxOrder:     maxOrder,
		freeLists:    make([][]uint64, maxOrder+1),
		freeCount:    make([]int, maxOrder+1),
		free:         make([]uint64, words),
		allocated:    make([]uint64, words),
		base:         base,
		stats: BuddyStats{
			TotalSize: totalSize,
		},
	}

	// Initially, the entire region is one free block at max order
	b.pushFree(maxOrder, 0)

	return b, nil
}

// Alloc allocates a block of at least the requested size.
//
// The returned block size will be rounded up to the next power of 2,
// and at least minBlockSize. Returns ErrOutOfMemory if no suitable
// block is available, ErrInvalidSize if size is 0 or exceeds totalSize.
//
// Thread-safe.
func (b *BuddyAllocator) Alloc(size uint64) (BuddyBlock, error) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if size == 0 || size > b.totalSize {
		return BuddyBlock{}, ErrInvalidSize
	}

	// Round up to power of 2 and at least minBlockSize
	allocSize := nextPowerOfTwo(size)
	if allocSize < b.minBlockSize {
		allocSize = b.minBlockSize
	}

	targetOrder := log2(allocSize / b.minBlockSize)
	if targetOrder > b.maxOrder {
		return BuddyBlock{}, ErrInvalidSize
	}

	// Find a free block, splitting larger blocks if necessary
	offset, ok := b.findAndSplit(targetOrder)
	if !ok {
		return BuddyBlock{}, ErrOutOfMemory
	}

	// Track allocation
	word, mask := b.bit(targetOrder, offset)
	b.allocated[word] |= mask
	b.stats.AllocatedSize += allocSize
	b.stats.AllocationCount++
	b.stats.TotalAllocated += allocSize
	if b.stats.AllocatedSize > b.stats.PeakAllocated {
		b.stats.PeakAllocated = b.stats.AllocatedSize
	}

	return BuddyBlock{
		Offset: offset,
		Size:   allocSize,
		order:  targetOrder,
	}, nil
}

// Free releases a previously allocated block.
//
// Returns ErrDoubleFree if the block was not allocated or already freed.
//
// Thread-safe.
func (b *BuddyAllocator) Free(block BuddyBlock) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	// Validate the block was allocated: its allocated bit is set only for
	// the offset and order Alloc returned.
	order := block.order
	if order < 0 || order > b.maxOrder || block.Offset >= b.totalSize ||
		block.Offset&(b.minBlockSize<<order-1) != 0 {
		return ErrDoubleFree
	}
	word, mask := b.bit(order, block.Offset)
	if b.allocated[word]&mask == 0 {
		return ErrDoubleFree
	}
	b.allocated[word] &^= mask

	blockSize := b.minBlockSize << order
	b.stats.AllocatedSize -= blockSize
	b.stats.AllocationCount--
	b.stats.TotalFreed += blockSize

	// Add to free list and merge with buddy if possible
	b.freeAndMerge(block.Offset, order)

	return nil
}

// Stats returns current allocator statistics.
// Thread-safe.
func (b *BuddyAllocator) Stats() BuddyStats {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.stats
}

// Reset releases all allocations and resets the allocator to initial state.
// Thread-safe.
func (b *BuddyAllocator) Reset() {
	b.mu.Lock()
	defer b.mu.Unlock()

	// Clear all free lists and both bitsets
	for i := range b.freeLists {
		b.freeLists[i] = b.freeLists[i][:0]
		b.freeCount[i] = 0
	}
	clear(b.free)
	clear(b.allocated)

	// Reset to single max-order block
	b.pushFree(b.maxOrder, 0)

	// Reset stats (keep totals for historical tracking)
	b.stats.AllocatedSize = 0
	b.stats.AllocationCount = 0
}

// bit returns the word and mask of a block's bit in the free and allocated
// bitsets.
func (b *BuddyAllocator) bit(order int, offset uint64) (int, uint64) {
	index := offset >> (b.minShift + uint(order))
	return b.base[order] + int(index/64), 1 << (index % 64)
}

// pushFree marks a block free and adds it to its order's free list.
func (b *BuddyAllocator) pushFree(order int, offset uint64) {
	list := b.freeLists[order]
	// Stale entries are dropped as they are popped; compact the list when
	// they outnumber the free blocks, so it never grows past twice the
	// number of blocks of its order (merges only make entries stale).
	if len(list) >= 2*b.freeCount[order]+16 {
		list = b.compactFreeList(order, list)
	}
	word, mask := b.bit(order, offset)
	b.free[word] |= mask
	b.freeCount[order]++
	b.freeLists[order] = append(list, offset)
}

// compactFreeList drops the stale entries of a free list, and duplicate
// entries of a block that was freed again after an entry of it went stale.
// The bits of the kept blocks are cleared while scanning to find duplicates
// and set again at the end.
func (b *BuddyAllocator) compactFreeList(order int, list []uint64) []uint64 {
	kept := list[:0]
	for _, offset := range list {
		word, mask := b.bit(order, offset)
		if b.free[word]&mask != 0 {
			b.free[word] &^= mask
			kept = append(kept, offset)
		}
	}
	for _, offset := range kept {
		word, mask := b.bit(order, offset)
		b.free[word] |= mask
	}
	return kept
}

// popFree takes a free block of the given order, dropping stale entries
// from the top of its free list.
func (b *BuddyAllocator) popFree(order int) (uint64, bool) {
	list := b.freeLists[order]
	for n := len(list); n > 0; n-- {
		offset := list[n-1]
		word, mask := b.bit(order, offset)
		if b.free[word]&mask == 0 {
			continue // stale: merged into its parent
		}
		b.free[word] &^= mask
		b.freeCount[order]--
		b.freeLists[order] = list[:n-1]
		return offset, true
	}
	b.freeLists[order] = list[:0]
	return 0, false
}

// findAndSplit finds a free block of the target order, splitting larger blocks if needed.
func (b *BuddyAllocator) findAndSplit(targetOrder int) (uint64, bool) {
	for order := targetOrder; order <= b.maxOrder; order++ {
		offset, ok := b.popFree(order)
		if !ok {
			continue
		}
		// Split down to the target order: each right half goes to the
		// free list, and the left half is split further.
		for ; order > targetOrder; order-- {
			b.stats.SplitCount++
			b.pushFree(order-1, offset+b.minBlockSize<<(order-1))
		}
		return offset, true
	}
	return 0, false // No suitable block found
}

// freeAndMerge frees a block, merging it with its buddy for as long as the
// buddy is free. A merged buddy's free bit is cleared and its free-list
// entry is left to be dropped when popped.
func (b *BuddyAllocator) freeAndMerge(offset uint64, order int) {
	for order < b.maxOrder {
		blockSize := b.minBlockSize << order
		word, mask := b.bit(order, offset^blockSize)
		if b.free[word]&mask == 0 {
			break
		}
		b.free[word] &^= mask
		b.freeCount[order]--
		b.stats.MergeCount++
		offset &^= blockSize // the parent starts at the left buddy
		order++
	}
	b.pushFree(order, offset)
}

// Helper functions

// isPowerOfTwo checks if n is a power of 2.
func isPowerOfTwo(n uint64) bool {
	return n > 0 && (n&(n-1)) == 0
}

// nextPowerOfTwo returns the smallest power of 2 >= n.
func nextPowerOfTwo(n uint64) uint64 {
	if n == 0 {
		return 1
	}
	if isPowerOfTwo(n) {
		return n
	}
	return 1 << (64 - bits.LeadingZeros64(n))
}

// log2 returns floor(log2(n)) for n > 0.
func log2(n uint64) int {
	if n == 0 {
		return 0
	}
	return 63 - bits.LeadingZeros64(n)
}
