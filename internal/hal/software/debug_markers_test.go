//go:build !(js && wasm)

package software

import (
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
)

// The software backend accepts debug markers and occlusion queries and does
// nothing with them.
func TestDebugMarkersAndOcclusionAreNoOps(t *testing.T) {
	var (
		enc     hal.CommandEncoder     = &CommandEncoder{}
		render  hal.RenderPassEncoder  = &RenderPassEncoder{}
		compute hal.ComputePassEncoder = &ComputePassEncoder{}
	)
	enc.BeginDebugMarker("a")
	enc.InsertDebugMarker("b")
	enc.EndDebugMarker()
	render.BeginDebugMarker("a")
	render.InsertDebugMarker("b")
	render.BeginOcclusionQuery(0)
	render.EndOcclusionQuery(0)
	render.EndDebugMarker()
	compute.BeginDebugMarker("a")
	compute.InsertDebugMarker("b")
	compute.EndDebugMarker()
}
