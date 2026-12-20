//go:build !(js && wasm)

package encoder

import (
	"sync"

	"github.com/trogonengine/gpu/internal/resource"
)

// setPool recycles the encode-time validation sets (CommandEncoder.usedBuffers
// and the others) from the command buffers that are spent to the encoders
// that record the next frames, so that a frame does not make and grow them
// again.
type setPool[K comparable, V any] struct{ pool sync.Pool }

// maxPooledSet is the size above which a spent set is left to the garbage
// collector: clearing it would cost more than making a new one, and the pool
// would keep its memory.
const maxPooledSet = 1024

// get returns an empty set.
func (p *setPool[K, V]) get() map[K]V {
	if m, ok := p.pool.Get().(map[K]V); ok {
		return m
	}
	return make(map[K]V)
}

// put empties m and keeps it for get. Nothing may use m afterwards.
func (p *setPool[K, V]) put(m map[K]V) {
	if m == nil || len(m) > maxPooledSet {
		return
	}
	clear(m)
	p.pool.Put(m)
}

var (
	bufferSets    setPool[*resource.Buffer, struct{}]
	textureSets   setPool[*resource.Texture, struct{}]
	bindGroupSets setPool[*resource.BindGroup, uint64]
	querySetSets  setPool[*resource.QuerySet, struct{}]
)
