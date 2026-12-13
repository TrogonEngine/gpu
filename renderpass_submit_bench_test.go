//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu_test

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// benchFrameIndex keeps the submission index live so the compiler cannot
// discard the measured Submit.
var benchFrameIndex uint64

// BenchmarkRenderPassSubmit records the frame of BenchmarkRenderPassChangingState
// (100 indexed draws that change the model group per draw) and submits it,
// so the cost of handing the frame's tracked references to the destroy queue
// and dropping them once the submission completes is part of each frame.
func BenchmarkRenderPassSubmit(b *testing.B) {
	s := newRenderBenchScene(b)
	desc := s.passDescriptor()
	queue := s.device.Queue()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := s.device.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := enc.BeginRenderPass(desc)
		if err != nil {
			b.Fatalf("BeginRenderPass: %v", err)
		}
		pass.SetPipeline(s.pipeline)
		pass.SetBindGroup(0, s.groups[0], nil)
		pass.SetVertexBuffer(0, s.vertex, 0)
		pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, 0)
		for d := 0; d < renderBenchDraws; d++ {
			pass.SetBindGroup(1, s.groups[d&1], nil)
			pass.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 6, InstanceCount: 1})
		}
		if err := pass.End(); err != nil {
			b.Fatalf("End: %v", err)
		}
		cmd, err := enc.Finish()
		if err != nil {
			b.Fatalf("Finish: %v", err)
		}
		index, err := queue.Submit(cmd)
		if err != nil {
			b.Fatalf("Submit: %v", err)
		}
		benchFrameIndex = index
	}
}
