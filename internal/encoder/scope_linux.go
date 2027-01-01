//go:build trogonnative && !android && (amd64 || arm64)

package encoder

import "runtime/native"

// RunVulkanDrawScope validates all state needed by the requested entry
// points and materializes pending bindings before native execution.
func (p *RenderPassEncoder) RunVulkanDrawScope(entry native.Scope, context, a, b uintptr, indexed bool) (int32, bool) {
	if p == nil || entry == (native.Scope{}) || p.test != nil {
		return 0, false
	}
	scope := p.core.VulkanDrawScope()
	if scope == nil || !p.validateDrawState("RunVulkanDrawScope") || indexed && !p.validateIndexState() {
		return 0, false
	}
	p.flushBindGroups()
	return scope.RunVulkanDrawScope(entry, context, a, b, indexed)
}
