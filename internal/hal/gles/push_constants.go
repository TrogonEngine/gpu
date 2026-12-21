// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// The GLES backend does not advertise FeaturePushConstants yet. naga writes
// var<immediate> as plain uniforms (glsl.TranslationInfo.ImmediateItems);
// emulating push constants means setting each of them with glUniform* after
// every SetPushConstants and pipeline change, as Rust wgpu-hal does. Core
// rejects SetPushConstants on a device without the feature, so these are
// never reached through the public API.

// SetPushConstants is a no-op.
func (e *RenderPassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, _ uint32, _ []byte) {
}

// SetPushConstants is a no-op.
func (e *ComputePassEncoder) SetPushConstants(_ hal.PipelineLayout, _ gputypes.ShaderStages, _ uint32, _ []byte) {
}
