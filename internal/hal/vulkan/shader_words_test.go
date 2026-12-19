//go:build !(js && wasm)

package vulkan

import (
	"slices"
	"sync"
	"testing"

	"github.com/trogonengine/gpu/internal/shaderir"
	"github.com/trogonengine/shader/spirv"
)

func TestShaderWordsCache(t *testing.T) {
	const source = "@compute @workgroup_size(1) fn main() {}"
	mod, err := shaderir.Lower(source)
	if err != nil {
		t.Fatal(err)
	}
	device := &Device{spirvOptions: spirv.DefaultOptions()}
	first, err := device.compileShaderWords(mod.IR)
	if err != nil || len(first) == 0 {
		t.Fatalf("first compile: %v", err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			words, err := device.compileShaderWords(mod.IR)
			if err != nil || len(words) == 0 || &words[0] != &first[0] {
				t.Errorf("cache miss: %v", err)
			}
		})
	}
	wg.Wait()
	other := &Device{spirvOptions: spirv.DefaultOptions()}
	separate, err := other.compileShaderWords(mod.IR)
	if err != nil || !slices.Equal(first, separate) || &first[0] == &separate[0] {
		t.Fatalf("device isolation: %v", err)
	}
	for range len(device.shaderWords.entries) {
		next, err := shaderir.Lower(source)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = device.compileShaderWords(next.IR); err != nil {
			t.Fatal(err)
		}
	}
	again, err := device.compileShaderWords(mod.IR)
	if err != nil || !slices.Equal(first, again) || &first[0] == &again[0] {
		t.Fatalf("expected eviction: %v", err)
	}
}
