//go:build !(js && wasm)

package encoder

import "github.com/gogpu/gputypes"

// Render bundles are available only in native builds. The public descriptors
// have the same shapes and are converted at the call boundary (ADR-070 S6).

// RenderBundleEncoderDescriptor describes the render pass compatibility of a
// render bundle recorded by a RenderBundleEncoder.
type RenderBundleEncoderDescriptor struct {
	Label              string
	ColorFormats       []gputypes.TextureFormat
	DepthStencilFormat gputypes.TextureFormat
	SampleCount        uint32
	DepthReadOnly      bool
	StencilReadOnly    bool
}

// RenderBundleDescriptor describes a completed render bundle.
type RenderBundleDescriptor struct {
	Label string
}
