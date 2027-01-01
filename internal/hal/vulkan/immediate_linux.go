//go:build trogonnative && trogonimmediate && !android && (amd64 || arm64)

package vulkan

// Refuse holding before core plans the pass. This selects core's separate
// transit recording for barriers discovered during immediate rendering.
const immediateRenderPasses = true
