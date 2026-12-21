// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm)

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	wgpu "github.com/trogonengine/gpu"
)

// TestRenderBundleIndirectDraws records DrawIndirect and DrawIndexedIndirect
// in a bundle and executes it twice. The argument buffer is written by
// Queue.WriteBuffer in the same submission, so the bundle's INDIRECT use must
// order the draws after the write. The left quad is drawn by a plain indirect
// draw with two instances, the right one by an indexed indirect draw with one:
// each execution adds the color once per instance.
func TestRenderBundleIndirectDraws(t *testing.T) {
	forEachDynamicOffsetDevice(t, gputypes.DownlevelFlagsIndirectExecution, func(t *testing.T, _ overrideBackend, device *wgpu.Device) {
		rig := newBundleRig(t, device)
		left := rig.group(t, [4]uint32{10, 0, 0, 10})
		right := rig.group(t, [4]uint32{0, 20, 0, 10})

		// Offset 0: DrawIndirectArgs {6 vertices, 2 instances, 0, 0}.
		// Offset 16: DrawIndexedIndirectArgs {6 indices, 1 instance, 0, 0, 0}.
		args := make([]byte, 36)
		putWords(args, []uint32{6, 2, 0, 0, 6, 1, 0, 0, 0})
		indirectBuf := newPublicBuffer(t, device, 36, wgpu.BufferUsageIndirect|wgpu.BufferUsageCopyDst)
		if err := device.Queue().WriteBuffer(indirectBuf, 0, args); err != nil {
			t.Fatalf("WriteBuffer: %v", err)
		}
		indices := make([]byte, 24)
		putWords(indices, []uint32{0, 1, 2, 3, 4, 5})
		indexBuf := newPublicBuffer(t, device, 24, wgpu.BufferUsageIndex|wgpu.BufferUsageCopyDst)
		if err := device.Queue().WriteBuffer(indexBuf, 0, indices); err != nil {
			t.Fatalf("WriteBuffer: %v", err)
		}

		bundle := recordBundle(t, device, func(enc *wgpu.RenderBundleEncoder) {
			enc.SetPipeline(rig.left)
			enc.SetBindGroup(0, left, nil)
			enc.DrawIndirect(indirectBuf, 0)
			enc.SetPipeline(rig.right)
			enc.SetBindGroup(0, right, nil)
			enc.SetIndexBuffer(indexBuf, gputypes.IndexFormatUint32, 0)
			enc.DrawIndexedIndirect(indirectBuf, 16)
		})
		px := newBundleTarget(t, device, 0).render(t, device, func(pass *wgpu.RenderPassEncoder) {
			pass.ExecuteBundles(bundle, bundle)
		})
		checkHalves(t, px, [4]uint32{40, 0, 0, 40}, [4]uint32{0, 40, 0, 20})
	})
}
