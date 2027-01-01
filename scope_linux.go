//go:build trogonnative && !android && (amd64 || arm64)

package wgpu

import "runtime/native"

// RunVulkanDrawScope enters a native routine on the current thread with the
// pass's validated pipeline and bindings. Its ABI is int32_t(uintptr_t x 6).
// Arguments are context, VkCommandBuffer, PFN_vkCmdDraw, PFN_vkCmdDrawIndexed,
// a and b. The indexed procedure is zero unless indexed is true.
//
// The routine may issue those draws immediately. It must respect buffer bounds,
// preserve all other pass state, never retain addresses or reenter the encoder,
// and return normally. All supplied addresses must be native and remain valid
// through return. It may call registered Go callbacks on unrelated state.
//
// The bool is true once called, even on a nonzero application status. False
// means no native routine ran (unsupported backend, held pass, missing entry
// or validation error). Use the trogonimmediate tag to request immediate passes.
func (p *RenderPassEncoder) RunVulkanDrawScope(entry native.Scope, context, a, b uintptr, indexed bool) (int32, bool) {
	if p == nil {
		return 0, false
	}
	return p.impl.RunVulkanDrawScope(entry, context, a, b, indexed)
}
