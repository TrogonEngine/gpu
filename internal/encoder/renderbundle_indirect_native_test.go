//go:build !(js && wasm)

package encoder

import (
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
)

// bundleIndirectRenderPass records indirect draws too.
type bundleIndirectRenderPass struct {
	*bundleTestRenderPass
}

func (p bundleIndirectRenderPass) DrawIndirect(_ hal.Buffer, offset uint64, drawCount uint32) {
	p.calls = append(p.calls, fmt.Sprintf("DrawIndirect(%d, %d)", offset, drawCount))
}

func (p bundleIndirectRenderPass) DrawIndexedIndirect(_ hal.Buffer, offset uint64, drawCount uint32) {
	p.calls = append(p.calls, fmt.Sprintf("DrawIndexedIndirect(%d, %d)", offset, drawCount))
}

func TestRenderBundleDrawIndirectValidation(t *testing.T) {
	rig := newBundleTestRig(t)
	other := newBundleTestRig(t)
	args := rig.buffer(t, gputypes.BufferUsageIndirect)
	vertexOnly := rig.buffer(t, gputypes.BufferUsageVertex)
	index := rig.buffer(t, gputypes.BufferUsageIndex)
	released := rig.buffer(t, gputypes.BufferUsageIndirect)
	released.Release()

	tests := []struct {
		name   string
		record func(e *RenderBundleEncoder)
		want   error
	}{
		{"no pipeline", func(e *RenderBundleEncoder) { e.DrawIndirect(args, 0) }, core.ErrDrawMissingPipeline},
		{"nil buffer", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.DrawIndirect(nil, 0)
		}, ErrBundleCommand},
		{"released buffer", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.DrawIndirect(released, 0)
		}, core.ErrReleased},
		{"buffer of another device", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.DrawIndirect(other.buffer(t, gputypes.BufferUsageIndirect), 0)
		}, ErrBundleDevice},
		{"missing indirect usage", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.DrawIndirect(vertexOnly, 0)
		}, core.ErrDrawIndirectBufferUsage},
		{"unaligned offset", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.DrawIndirect(args, 2)
		}, core.ErrDrawIndirectOffsetAlignment},
		{"record past the end", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.DrawIndirect(args, 256-12)
		}, core.ErrDrawIndirectBufferOverrun},
		{"indexed record past the end", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.SetIndexBuffer(index, gputypes.IndexFormatUint16, 0)
			e.DrawIndexedIndirect(args, 256-16)
		}, core.ErrDrawIndirectBufferOverrun},
		{"indexed without index buffer", func(e *RenderBundleEncoder) {
			e.SetPipeline(rig.pipeline(rgba8Formats))
			e.DrawIndexedIndirect(args, 0)
		}, core.ErrDrawMissingIndexBuffer},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			enc := rig.encoder(t, nil)
			tt.record(enc)
			bundle, err := enc.Finish(nil)
			if bundle != nil || !errors.Is(err, tt.want) {
				t.Fatalf("Finish() = (%v, %v), want %v", bundle, err, tt.want)
			}
		})
	}
}

// TestRenderBundleDrawIndirectReplay checks that a bundle's indirect draws
// reach the backend pass with their offsets, one draw each, after the
// bindings they need.
func TestRenderBundleDrawIndirectReplay(t *testing.T) {
	rig := newBundleTestRig(t)
	layout := rebindLayout(false)
	group := rig.group(layout)
	pipe := rig.pipeline(rgba8Formats, layout)
	args := rig.buffer(t, gputypes.BufferUsageIndirect|gputypes.BufferUsageIndex)

	enc := rig.encoder(t, nil)
	enc.SetPipeline(pipe)
	enc.SetBindGroup(0, group, nil)
	enc.DrawIndirect(args, 16)
	enc.SetIndexBuffer(args, gputypes.IndexFormatUint32, 0)
	enc.DrawIndexedIndirect(args, 236)
	bundle, err := enc.Finish(nil)
	if err != nil {
		t.Fatalf("Finish() error = %v", err)
	}
	if !slices.Contains(bundle.buffers, args) {
		t.Fatalf("bundle buffers = %v, want the indirect buffer tracked", bundle.buffers)
	}

	pass := bundleIndirectRenderPass{rig.pass}
	if err := bundle.replay(pass); err != nil {
		t.Fatalf("replay() error = %v", err)
	}
	want := []string{
		"SetPipeline", "SetBindGroup(0, [])", "DrawIndirect(16, 1)",
		"SetIndexBuffer(" + gputypes.IndexFormatUint32.String() + ", 0)", "DrawIndexedIndirect(236, 1)",
	}
	if !slices.Equal(rig.pass.calls, want) {
		t.Fatalf("backend calls =\n%q\nwant\n%q", rig.pass.calls, want)
	}
}
