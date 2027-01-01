//go:build trogonnative && !android && (amd64 || arm64)

package core

import "runtime/native"

// VulkanDrawScope is an optional extension on an immediate Vulkan pass.
type VulkanDrawScope interface {
	RunVulkanDrawScope(entry native.Scope, context, a, b uintptr, indexed bool) (int32, bool)
}

func (p *CoreRenderPassEncoder) VulkanDrawScope() VulkanDrawScope {
	if p == nil || p.ended || p.held {
		return nil
	}
	scope, _ := p.raw.(VulkanDrawScope)
	return scope
}
