//go:build !(js && wasm) && (!trogonimmediate || !trogonnative || !linux || android || (!amd64 && !arm64))

package vulkan

const immediateRenderPasses = false
