//go:build !(js && wasm)

package noop_test

import (
	"slices"
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/noop"
)

// The noop encoder logs the debug markers and occlusion queries of itself
// and its passes in one ordered log, and ResetAll clears it.
func TestNoopMarkerLog(t *testing.T) {
	device, cleanup := createTestDevice(t)
	defer cleanup()
	raw, err := device.CreateCommandEncoder(&hal.CommandEncoderDescriptor{Label: "markers"})
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	enc := raw.(*noop.CommandEncoder)
	if enc.Markers() != nil {
		t.Fatalf("new encoder has markers %q", enc.Markers())
	}
	enc.BeginDebugMarker("frame")
	enc.InsertDebugMarker("start")
	pass := enc.BeginRenderPass(&hal.RenderPassDescriptor{})
	pass.BeginDebugMarker("draws")
	pass.BeginOcclusionQuery(3)
	pass.EndOcclusionQuery(3)
	pass.InsertDebugMarker("d")
	pass.EndDebugMarker()
	pass.End()
	compute := enc.BeginComputePass(&hal.ComputePassDescriptor{})
	compute.BeginDebugMarker("dispatches")
	compute.InsertDebugMarker("x")
	compute.EndDebugMarker()
	compute.End()
	enc.EndDebugMarker()
	want := []string{
		"push frame", "insert start",
		"push draws", "begin occlusion 3", "end occlusion 3", "insert d", "pop",
		"push dispatches", "insert x", "pop",
		"pop",
	}
	if got := enc.Markers(); !slices.Equal(got, want) {
		t.Fatalf("Markers() = %q, want %q", got, want)
	}
	enc.ResetAll(nil)
	if got := enc.Markers(); len(got) != 0 {
		t.Fatalf("Markers() after ResetAll = %q, want none", got)
	}
}
