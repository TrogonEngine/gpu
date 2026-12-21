//go:build !(js && wasm)

package encoder

import (
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/pipeline"
	"github.com/trogonengine/gpu/internal/resource"
)

// Render bundles are recorded and replayed by core, not by the backends:
// the encoder records a command list, Finish validates it and resolves the
// bind groups through a binder, and ExecuteBundles replays the resolved list
// into the render pass's backend encoder. Every backend runs bundles, and a
// bundle's draws see only the state the bundle itself set.
//
// Reference: Rust wgpu-core command/bundle.rs (RenderBundleEncoder,
// RenderBundleEncoder::finish, RenderBundle::execute).
//
// The types lived in the root package until ADR-070 S6; their signatures name
// the domain's handle types (pipeline.RenderPipeline, resource.BindGroup,
// resource.Buffer), and the root declaration layer converts at the call
// boundary. The recording model and the constructor live in
// renderbundle_recording_native.go, the execution path in
// renderbundle_execute.go.

// RenderBundleEncoder records reusable render commands. The commands are
// validated by Finish, which reports the first invalid one.
//
// NOT thread-safe.
type RenderBundleEncoder struct {
	device core.DeviceView
	label  string
	// The recording lives behind a pointer so RenderBundleEncoder stays a
	// comparable type, as it was before core recorded bundles.
	*bundleRecording
	finished atomic.Bool
}

// record appends a command unless the encoder is finished.
//
// A nil receiver is the public zero value: the pre-move encoder returned early
// on its nil recording, so a recording call on a zero-value public
// RenderBundleEncoder is a silent no-op rather than a panic (ADR-070 §6).
func (e *RenderBundleEncoder) record(cmd bundleCommand) {
	if e == nil || e.finished.Load() || e.bundleRecording == nil {
		return
	}
	if e.commands == nil && e.pooled == nil {
		e.takePooledCommands()
	}
	e.commands = append(e.commands, cmd)
}

// bundleCommandPool recycles the recorded command lists of finished render
// bundle encoders, so recording the next bundle does not grow its list from
// empty again. It holds *[]bundleCommand boxes with length 0 whose elements
// are all zero, so a pooled list keeps no resource alive.
var bundleCommandPool sync.Pool

// maxPooledBundleCommands bounds the capacity of a pooled list (about 450 KB),
// so one very large bundle does not stay pinned in the pool.
const maxPooledBundleCommands = 4096

// takePooledCommands starts the recording on a recycled command list, if the
// pool has one.
func (e *RenderBundleEncoder) takePooledCommands() {
	box, ok := bundleCommandPool.Get().(*[]bundleCommand)
	if !ok {
		return
	}
	e.pooled = box
	e.commands = *box
}

// recycleCommands zeroes a recorded command list that Finish no longer needs
// and returns it to the pool. Nothing may keep a reference to commands or to
// its elements afterwards: the resolved list of the bundle is a separate
// slice, and the offsets it holds are copies made by the binder.
func recycleCommands(box *[]bundleCommand, commands []bundleCommand) {
	if cap(commands) == 0 || cap(commands) > maxPooledBundleCommands {
		return
	}
	clear(commands)
	if box == nil {
		box = new([]bundleCommand)
	}
	*box = commands[:0]
	bundleCommandPool.Put(box)
}

// SetPipeline sets the render pipeline for the following draws.
func (e *RenderBundleEncoder) SetPipeline(pl *pipeline.RenderPipeline) {
	e.record(bundleCommand{kind: bundleSetPipeline, pipeline: pl})
}

// SetBindGroup sets a bind group for the given index. It may come before
// SetPipeline; the bundle binds it at the next draw whose pipeline uses it.
// The offsets are copied.
func (e *RenderBundleEncoder) SetBindGroup(index uint32, group *resource.BindGroup, offsets []uint32) {
	var copied []uint32
	if len(offsets) > 0 {
		copied = append(copied, offsets...)
	}
	e.record(bundleCommand{kind: bundleSetBindGroup, slot: index, group: group, offsets: copied})
}

// SetVertexBuffer sets a vertex buffer for the given slot.
func (e *RenderBundleEncoder) SetVertexBuffer(slot uint32, buffer *resource.Buffer, offset uint64) {
	e.record(bundleCommand{kind: bundleSetVertexBuffer, slot: slot, buffer: buffer, offset: offset})
}

// SetIndexBuffer sets the index buffer.
func (e *RenderBundleEncoder) SetIndexBuffer(buffer *resource.Buffer, format gputypes.IndexFormat, offset uint64) {
	e.record(bundleCommand{kind: bundleSetIndexBuffer, buffer: buffer, format: format, offset: offset})
}

// Draw draws primitives.
func (e *RenderBundleEncoder) Draw(args gputypes.DrawArgs) {
	e.record(bundleCommand{kind: bundleDraw, draw: args})
}

// DrawIndexed draws indexed primitives.
func (e *RenderBundleEncoder) DrawIndexed(args gputypes.DrawIndexedArgs) {
	e.record(bundleCommand{kind: bundleDrawIndexed, drawIndexed: args})
}

// DrawIndirect draws primitives with the DrawIndirectArgs (16 bytes) that
// buffer holds at offset.
func (e *RenderBundleEncoder) DrawIndirect(buffer *resource.Buffer, offset uint64) {
	e.record(bundleCommand{kind: bundleDrawIndirect, buffer: buffer, offset: offset})
}

// DrawIndexedIndirect draws indexed primitives with the
// DrawIndexedIndirectArgs (20 bytes) that buffer holds at offset.
func (e *RenderBundleEncoder) DrawIndexedIndirect(buffer *resource.Buffer, offset uint64) {
	e.record(bundleCommand{kind: bundleDrawIndexedIndirect, buffer: buffer, offset: offset})
}

// Finish validates the recorded commands and returns the reusable render
// bundle, or the first validation error. The encoder cannot be used again.
func (e *RenderBundleEncoder) Finish(desc *RenderBundleDescriptor) (*RenderBundle, error) {
	if e == nil || e.device == nil || e.bundleRecording == nil || e.finished.Swap(true) {
		return nil, fmt.Errorf("wgpu: RenderBundleEncoder.Finish: %w", core.ErrReleased)
	}
	commands, box := e.commands, e.pooled
	e.commands, e.pooled = nil, nil
	defer recycleCommands(box, commands)
	if e.device.IsReleased() {
		return nil, fmt.Errorf("wgpu: RenderBundleEncoder.Finish: device: %w", core.ErrReleased)
	}

	label := ""
	if desc != nil {
		label = desc.Label
	}
	state := newBundleState(e.device, &e.target)
	// The resolved list holds about as many commands as were recorded: a
	// recorded SetBindGroup is dropped and emitted again before the draws
	// that use it. Reserve that once instead of growing it command by
	// command.
	state.commands = make([]bundleCommand, 0, len(commands))
	for i := range commands {
		if err := state.apply(&commands[i]); err != nil {
			return nil, fmt.Errorf("wgpu: RenderBundleEncoder.Finish: encoder %q, command %d: %w", e.label, i, err)
		}
	}
	if err := state.checkDebugGroups(); err != nil {
		return nil, fmt.Errorf("wgpu: RenderBundleEncoder.Finish: encoder %q: %w", e.label, err)
	}
	return state.build(label), nil
}

// RenderBundle is a reusable sequence of render commands.
type RenderBundle struct {
	device core.DeviceView
	label  string
	// The contents live behind a pointer so RenderBundle stays a comparable
	// type, as it was before core recorded bundles.
	*bundleContents
	released atomic.Bool
}

// Release drops the bundle's references to its resources. Submissions that
// executed the bundle hold references of their own until the GPU completes
// them. It is safe to call Release more than once.
func (b *RenderBundle) Release() {
	if b == nil || b.released.Swap(true) {
		return
	}
	if b.bundleContents == nil {
		return
	}
	for _, ref := range b.refs {
		ref.Drop()
	}
	b.refs = nil
}

// NewEmptyBundleForTest returns a bundle with no commands for a render pass
// with no attachments. The public creation path refuses a descriptor without
// an attachment, and the root package's ExecuteBundles pass-state test needs
// exactly this compatible empty bundle. Test support only.
func NewEmptyBundleForTest(device core.DeviceView) *RenderBundle {
	return &RenderBundle{
		device: device,
		bundleContents: &bundleContents{
			target: renderBundleTarget{context: core.RenderPassContext{SampleCount: 1}, depthReadOnly: true, stencilReadOnly: true},
			scope:  core.NewRenderBundleScope(),
		},
	}
}

// replay records the bundle's resolved commands into a backend render pass.
// Finish validated them, so no state is tracked here.
// Matches Rust wgpu-core command/bundle.rs RenderBundle::execute.
func (b *RenderBundle) replay(raw hal.RenderPassEncoder) error {
	if raw == nil {
		return nil
	}
	for i := range b.commands {
		cmd := &b.commands[i]
		switch cmd.kind {
		case bundleSetPipeline:
			raw.SetPipeline(cmd.pipeline.HAL())
		case bundleSetBindGroup:
			raw.SetBindGroup(cmd.slot, cmd.group.HAL(), cmd.offsets)
		case bundleSetPushConstants:
			if layout := cmd.pipeline.PushConstants(); layout.HAL() != nil {
				raw.SetPushConstants(layout.HAL(), cmd.push.stages, cmd.slot, cmd.push.data)
			}
		case bundleSetVertexBuffer:
			buffer := cmd.buffer.HALBuffer()
			if buffer == nil {
				return fmt.Errorf("vertex buffer %q: %w", cmd.buffer.Label(), core.ErrResourceDestroyed)
			}
			raw.SetVertexBuffer(cmd.slot, buffer, cmd.offset)
		case bundleSetIndexBuffer:
			buffer := cmd.buffer.HALBuffer()
			if buffer == nil {
				return fmt.Errorf("index buffer %q: %w", cmd.buffer.Label(), core.ErrResourceDestroyed)
			}
			raw.SetIndexBuffer(buffer, cmd.format, cmd.offset)
		case bundleDraw:
			raw.Draw(cmd.draw)
		case bundleDrawIndexed:
			raw.DrawIndexed(cmd.drawIndexed)
		case bundleDrawIndirect, bundleDrawIndexedIndirect:
			buffer := cmd.buffer.HALBuffer()
			if buffer == nil {
				return fmt.Errorf("indirect buffer %q: %w", cmd.buffer.Label(), core.ErrResourceDestroyed)
			}
			if cmd.kind == bundleDrawIndirect {
				raw.DrawIndirect(buffer, cmd.offset, 1)
			} else {
				raw.DrawIndexedIndirect(buffer, cmd.offset, 1)
			}
		case bundlePushDebugGroup:
			raw.BeginDebugMarker(cmd.label)
		case bundlePopDebugGroup:
			raw.EndDebugMarker()
		case bundleInsertDebugMarker:
			raw.InsertDebugMarker(cmd.label)
		}
	}
	return nil
}
