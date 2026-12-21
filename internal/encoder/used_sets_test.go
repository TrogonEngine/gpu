//go:build !(js && wasm)

package encoder

import (
	"testing"

	"github.com/trogonengine/gpu/internal/resource"
)

// A set put back comes out of the pool empty, and a nil or oversized set is
// not kept.
func TestSetPool(t *testing.T) {
	var pool setPool[*resource.Buffer, struct{}]
	pool.put(nil)
	m := pool.get()
	if m == nil || len(m) != 0 {
		t.Fatalf("get returned %v", m)
	}
	m[&resource.Buffer{}] = struct{}{}
	pool.put(m)
	if len(m) != 0 {
		t.Fatal("put did not empty the set")
	}

	big := make(map[*resource.Buffer]struct{}, maxPooledSet+1)
	for range maxPooledSet + 1 {
		big[&resource.Buffer{}] = struct{}{}
	}
	pool.put(big)
	if len(big) != maxPooledSet+1 {
		t.Fatal("an oversized set was cleared for the pool")
	}
}

// A finished command buffer hands its encoder's sets back to the pools once
// it is spent, and a buffer whose sets the caller gave keeps them out.
func TestCommandBufferReturnsPooledSets(t *testing.T) {
	cb := &CommandBuffer{
		usedBuffers:    bufferSets.get(),
		usedTextures:   textureSets.get(),
		usedBindGroups: bindGroupSets.get(),
		usedQuerySets:  querySetSets.get(),
		pooledSets:     true,
	}
	buffers := cb.usedBuffers
	buffers[&resource.Buffer{}] = struct{}{}
	cb.dropUsedSets()
	if cb.pooledSets || cb.usedBuffers != nil || len(buffers) != 0 {
		t.Fatal("dropUsedSets did not return the pooled sets")
	}

	given := map[*resource.Buffer]struct{}{{}: {}}
	cb.SetUsedSetsForTest(given, nil, nil)
	cb.dropUsedSets()
	if len(given) != 1 {
		t.Fatal("dropUsedSets cleared a set it does not own")
	}
}
