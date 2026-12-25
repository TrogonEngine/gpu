//go:build !(js && wasm) && !(linux && !android && (amd64 || arm64))

package vulkan

// returnDriverHeap does nothing: only glibc is known to keep the memory of a
// destroyed device; see heap_linux.go.
func returnDriverHeap() {}
