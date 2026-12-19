//go:build !(js && wasm)

package vulkan

import (
	"sync"
	"weak"

	"github.com/trogonengine/gpu/internal/shaderir"
	"github.com/trogonengine/shader/ir"
)

// Core already shares immutable validated WGSL modules. Keep up to 1 MiB of
// generated words per device without retaining the modules after core evicts
// them. Device compilation options are fixed at device creation. Specialization
// and per-stage compilation use different options and bypass this cache.
type shaderWordCache struct {
	mu      sync.Mutex
	entries [64]shaderWordEntry
	next    int
}

type shaderWordEntry struct {
	key   weak.Pointer[ir.Module]
	words []uint32
}

func (d *Device) compileShaderWords(module *ir.Module) ([]uint32, error) {
	c := &d.shaderWords
	key := weak.Make(module)
	if words := c.lookup(key); words != nil {
		return words, nil
	}
	words, err := shaderir.SPIRV(module, d.spirvOptions)
	if err == nil && cap(words) <= 4096 {
		c.mu.Lock()
		c.entries[c.next] = shaderWordEntry{key, words}
		c.next = (c.next + 1) % len(c.entries)
		c.mu.Unlock()
	}
	return words, err
}

func (c *shaderWordCache) lookup(key weak.Pointer[ir.Module]) []uint32 {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := range c.entries {
		if c.entries[i].key == key {
			return c.entries[i].words
		}
	}
	return nil
}
