//go:build trogonnative && !android && (amd64 || arm64)

// SPDX-License-Identifier: MIT

package vulkan

import "runtime/native"

// RunVulkanDrawScope uses the same active command buffer as ordinary draws.
func (p *RenderPassEncoder) RunVulkanDrawScope(entry native.Scope, context, a, b uintptr, indexed bool) (int32, bool) {
	if !p.begun || p.encoder == nil || p.encoder.active == 0 || p.pipeline == nil {
		return 0, false
	}
	return p.encoder.rec().RunDrawScope(p.encoder.active, entry, context, a, b, indexed)
}
