//go:build !(js && wasm)

package wgpu

import (
	"errors"
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/noop"
	"github.com/trogonengine/gpu/internal/resource"
)

func newTestOcclusionSet(raw hal.QuerySet, device *Device, count uint32) *QuerySet {
	return &QuerySet{impl: resource.NewQuerySet(
		core.NewQuerySet(raw, device.impl.Core(), hal.QueryTypeOcclusion, count, "occlusion"),
		testDeviceView(device),
	)}
}

// The public debug markers and occlusion queries reach the backend in order,
// and the pass's occlusion query set reaches the backend's descriptor.
func TestDebugMarkersAndOcclusionQueries(t *testing.T) {
	raw := &testHALResource{}
	h := &captureDevice{Device: &noop.Device{}}
	device := newCaptureDevice(h)
	set := newTestOcclusionSet(raw, device, 2)
	backend := &noop.CommandEncoder{}
	command := &captureCommandEncoder{
		CommandEncoder: backend,
		renderPass:     &captureRenderPass{RenderPassEncoder: backend.BeginRenderPass(nil).(*noop.RenderPassEncoder)},
	}
	h.commandEncoder = command
	encoder, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	encoder.PushDebugGroup("frame")
	encoder.InsertDebugMarker("start")
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{OcclusionQuerySet: set})
	if err != nil {
		t.Fatal(err)
	}
	if command.renderPassDesc == nil || command.renderPassDesc.OcclusionQuerySet != raw {
		t.Fatalf("backend descriptor = %+v, want the occlusion query set", command.renderPassDesc)
	}
	pass.PushDebugGroup("draws")
	pass.BeginOcclusionQuery(1)
	pass.EndOcclusionQuery()
	pass.InsertDebugMarker("d")
	pass.PopDebugGroup()
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	compute, err := encoder.BeginComputePass(nil)
	if err != nil {
		t.Fatal(err)
	}
	compute.PushDebugGroup("dispatches")
	compute.InsertDebugMarker("x")
	compute.PopDebugGroup()
	if err := compute.End(); err != nil {
		t.Fatal(err)
	}
	encoder.PopDebugGroup()
	if _, err := encoder.Finish(); err != nil {
		t.Fatal(err)
	}
	want := []string{
		"push frame", "insert start",
		"push draws", "begin occlusion 1", "end occlusion 1", "insert d", "pop",
		"pop",
	}
	if got := backend.Markers(); !slices.Equal(got, want) {
		t.Fatalf("backend markers = %q, want %q", got, want)
	}
}

// Unbalanced groups and invalid occlusion queries surface as the exported
// errors.
func TestDebugMarkerAndOcclusionErrors(t *testing.T) {
	h := &captureDevice{Device: &noop.Device{}}
	device := newCaptureDevice(h)
	newEncoder := func() *CommandEncoder {
		backend := &noop.CommandEncoder{}
		h.commandEncoder = &captureCommandEncoder{
			CommandEncoder: backend,
			renderPass:     &captureRenderPass{RenderPassEncoder: backend.BeginRenderPass(nil).(*noop.RenderPassEncoder)},
		}
		encoder, err := device.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatal(err)
		}
		return encoder
	}

	encoder := newEncoder()
	encoder.PopDebugGroup()
	if _, err := encoder.Finish(); !errors.Is(err, ErrDebugGroupUnderflow) {
		t.Fatalf("Finish after an unmatched pop = %v, want ErrDebugGroupUnderflow", err)
	}

	encoder = newEncoder()
	encoder.PushDebugGroup("open")
	if _, err := encoder.Finish(); !errors.Is(err, ErrDebugGroupOpen) {
		t.Fatalf("Finish with an open group = %v, want ErrDebugGroupOpen", err)
	}

	encoder = newEncoder()
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{})
	if err != nil {
		t.Fatal(err)
	}
	pass.BeginOcclusionQuery(0)
	_ = pass.End()
	if _, err := encoder.Finish(); !errors.Is(err, ErrOcclusionQuery) {
		t.Fatalf("Finish after a query without a set = %v, want ErrOcclusionQuery", err)
	}
}

func TestRenderPassDescriptorToHALOcclusion(t *testing.T) {
	raw := &testHALResource{}
	device := newCaptureDevice(&captureDevice{Device: &noop.Device{}})
	set := newTestOcclusionSet(raw, device, 1)
	if got := (&RenderPassDescriptor{OcclusionQuerySet: set}).toHAL().OcclusionQuerySet; got != raw {
		t.Fatalf("toHAL OcclusionQuerySet = %v, want the raw set", got)
	}
	if got := (&RenderPassDescriptor{}).toHAL().OcclusionQuerySet; got != nil {
		t.Fatalf("toHAL OcclusionQuerySet = %v, want nil", got)
	}
}

func TestRenderBundleDebugMarkersPublic(t *testing.T) {
	device := newCaptureDevice(&captureDevice{Device: &noop.Device{}})
	enc, err := device.CreateRenderBundleEncoder(&RenderBundleEncoderDescriptor{
		ColorFormats: []gputypes.TextureFormat{gputypes.TextureFormatRGBA8Unorm},
	})
	if err != nil {
		t.Fatal(err)
	}
	enc.PushDebugGroup("bundle")
	enc.InsertDebugMarker("inside")
	enc.PopDebugGroup()
	bundle, err := enc.Finish(nil)
	if err != nil {
		t.Fatal(err)
	}
	bundle.Release()

	enc, err = device.CreateRenderBundleEncoder(&RenderBundleEncoderDescriptor{
		ColorFormats: []gputypes.TextureFormat{gputypes.TextureFormatRGBA8Unorm},
	})
	if err != nil {
		t.Fatal(err)
	}
	enc.PushDebugGroup("open")
	if _, err := enc.Finish(nil); !errors.Is(err, ErrDebugGroupOpen) {
		t.Fatalf("bundle Finish with an open group = %v, want ErrDebugGroupOpen", err)
	}
}
