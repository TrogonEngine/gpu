//go:build !(js && wasm)

package core

import (
	"errors"
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core/track"
	"github.com/trogonengine/gpu/internal/hal"
)

// recordingCommandBuffer is a HAL command buffer with an identity, so tests
// can check the order of the command buffers an encoder produced.
type recordingCommandBuffer struct {
	mockCommandBuffer
	id int
}

// recordingEncoder is a HAL command encoder that logs, per recording, the
// commands that matter for pass usage tracking: barriers, passes, dispatches.
type recordingEncoder struct {
	mockCommandEncoder
	nextID  int
	current int
	open    bool
	log     map[int][]string
	texture map[int][]hal.TextureBarrier
}

func newRecordingEncoder() *recordingEncoder {
	// The creator begins the first recording (see CreateCommandEncoderWithHAL).
	return &recordingEncoder{
		nextID:  1,
		open:    true,
		log:     map[int][]string{},
		texture: map[int][]hal.TextureBarrier{},
	}
}

func (r *recordingEncoder) record(event string) {
	r.log[r.current] = append(r.log[r.current], event)
}

func (r *recordingEncoder) BeginEncoding(string) error {
	r.current = r.nextID
	r.nextID++
	r.open = true
	return nil
}

func (r *recordingEncoder) EndEncoding() (hal.CommandBuffer, error) {
	r.open = false
	return recordingCommandBuffer{id: r.current}, nil
}

func (r *recordingEncoder) TransitionTextures(barriers []hal.TextureBarrier) {
	r.record("texture barrier")
	r.texture[r.current] = append(r.texture[r.current], barriers...)
}

func (r *recordingEncoder) TransitionBuffers([]hal.BufferBarrier) {
	r.record("buffer barrier")
}

func (r *recordingEncoder) BeginRenderPass(*hal.RenderPassDescriptor) hal.RenderPassEncoder {
	r.record("render pass")
	return mockRenderPassEncoder{}
}

func (r *recordingEncoder) BeginComputePass(*hal.ComputePassDescriptor) hal.ComputePassEncoder {
	r.record("compute pass")
	return recordingComputePass{encoder: r}
}

type recordingComputePass struct {
	mockComputePassEncoder
	encoder *recordingEncoder
}

func (p recordingComputePass) Dispatch(_, _, _ uint32) { p.encoder.record("dispatch") }

// namedTexture is a HAL texture distinguishable from other mock textures.
type namedTexture struct {
	mockTexture
	name string
}

func newPassUsageTestEncoder(t testing.TB) (*CoreCommandEncoder, *recordingEncoder, *Device) {
	t.Helper()
	device := NewDevice(&mockHALDevice{}, transitionsTestAdapter(), gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")
	rec := newRecordingEncoder()
	enc, err := device.CreateCommandEncoderWithHAL(rec, "pass-usage")
	if err != nil {
		t.Fatalf("CreateCommandEncoderWithHAL: %v", err)
	}
	return enc, rec, device
}

func newPassUsageTestTexture(device *Device, name string) *Texture {
	return NewTexture(
		namedTexture{name: name}, device,
		gputypes.TextureFormatRGBA8Unorm, gputypes.TextureDimension2D,
		gputypes.TextureUsageStorageBinding|gputypes.TextureUsageTextureBinding|gputypes.TextureUsageRenderAttachment,
		gputypes.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 1},
		1, 1, name,
	)
}

func textureUses(texture *Texture, usage track.TextureUses) *BindGroupUsages {
	return &BindGroupUsages{Textures: []BindGroupTextureUse{{Texture: texture, Usage: usage}}}
}

func dispatchOnce(t *testing.T, enc *CoreCommandEncoder, groups ...*BindGroupUsages) {
	t.Helper()
	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		t.Fatalf("BeginComputePass: %v", err)
	}
	if err := pass.FlushDispatch(groups, nil, track.BufferUsesNone); err != nil {
		t.Fatalf("FlushDispatch: %v", err)
	}
	pass.Dispatch(1, 1, 1)
	if err := pass.End(); err != nil {
		t.Fatalf("compute End: %v", err)
	}
}

func commandBufferIDs(t *testing.T, cb *CoreCommandBuffer) []int {
	t.Helper()
	list := cb.HalBufferList()
	ids := make([]int, 0, len(list))
	for _, raw := range list {
		rcb, ok := raw.(recordingCommandBuffer)
		if !ok {
			t.Fatalf("unexpected command buffer %T", raw)
		}
		ids = append(ids, rcb.id)
	}
	return ids
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// A storage texture written by a dispatch and sampled in a later render pass
// of the same encoder needs a barrier ahead of the pass. The pass gets its own
// command buffer and a transit command buffer holding the barrier is placed
// before it (ray-traced-triangle: compute writes, fullscreen blit samples).
func TestRenderPass_BindGroupTransitionGoesInTransitCommandBuffer(t *testing.T) {
	enc, rec, device := newPassUsageTestEncoder(t)
	storage := newPassUsageTestTexture(device, "storage")

	dispatchOnce(t, enc, textureUses(storage, track.TextureUsesStorageWrite))

	pass, err := enc.BeginRenderPass(&RenderPassDescriptor{Label: "blit"})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	if err := pass.MergeBindGroup(textureUses(storage, track.TextureUsesResource)); err != nil {
		t.Fatalf("MergeBindGroup: %v", err)
	}
	pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
	if err := pass.End(); err != nil {
		t.Fatalf("render End: %v", err)
	}

	cb, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	// Recording 0: compute; 1: render pass; 2: transit, submitted before 1.
	if got, want := commandBufferIDs(t, cb), []int{0, 2, 1}; !equalInts(got, want) {
		t.Fatalf("command buffer order = %v, want %v", got, want)
	}
	if got := rec.log[1]; len(got) != 1 || got[0] != "render pass" {
		t.Errorf("render pass command buffer = %v, want only the pass", got)
	}
	barriers := rec.texture[2]
	if len(barriers) != 1 {
		t.Fatalf("transit texture barriers = %d, want 1", len(barriers))
	}
	if barriers[0].Texture != (namedTexture{name: "storage"}) {
		t.Errorf("transit barrier texture = %v, want storage", barriers[0].Texture)
	}
	if barriers[0].Usage.OldUsage != gputypes.TextureUsageStorageBinding ||
		barriers[0].Usage.NewUsage != gputypes.TextureUsageTextureBinding {
		t.Errorf("transit barrier = %v -> %v, want StorageBinding -> TextureBinding",
			barriers[0].Usage.OldUsage, barriers[0].Usage.NewUsage)
	}
	if got := cb.TextureScope().EndUsage(storage.TrackingData().Index()); got != track.TextureUsesResource {
		t.Errorf("end usage = %v, want Resource", got)
	}
}

// A render pass at the start of an encoder needs no transit command buffer
// (the submit-time barrier covers first uses), so it stays in the one
// recording the encoder began with.
func TestRenderPass_FirstCommandKeepsSingleCommandBuffer(t *testing.T) {
	enc, rec, device := newPassUsageTestEncoder(t)
	texture := newPassUsageTestTexture(device, "sampled")

	pass, err := enc.BeginRenderPass(&RenderPassDescriptor{Label: "first"})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	if err := pass.MergeBindGroup(textureUses(texture, track.TextureUsesResource)); err != nil {
		t.Fatalf("MergeBindGroup: %v", err)
	}
	if err := pass.End(); err != nil {
		t.Fatalf("render End: %v", err)
	}
	cb, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if enc.renderScope != nil || pass.scope != nil {
		t.Fatal("finished encoder or ended pass still holds render scratch")
	}
	if got := len(cb.HalBufferList()); got != 1 {
		t.Errorf("command buffers = %d, want 1", got)
	}
	if len(rec.texture) != 0 {
		t.Errorf("unexpected barriers: %v", rec.texture)
	}
	if got := cb.TextureScope().StartUsage(texture.TrackingData().Index()); got != track.TextureUsesResource {
		t.Errorf("start usage = %v, want Resource", got)
	}
}

// Commands after a transit-split render pass go into a new recording that is
// submitted after the pass.
func TestRenderPass_CommandsAfterSplitReopenRecording(t *testing.T) {
	enc, rec, device := newPassUsageTestEncoder(t)
	storage := newPassUsageTestTexture(device, "storage")

	dispatchOnce(t, enc, textureUses(storage, track.TextureUsesStorageWrite))
	pass, err := enc.BeginRenderPass(&RenderPassDescriptor{Label: "blit"})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	if err := pass.MergeBindGroup(textureUses(storage, track.TextureUsesResource)); err != nil {
		t.Fatalf("MergeBindGroup: %v", err)
	}
	if err := pass.End(); err != nil {
		t.Fatalf("render End: %v", err)
	}
	if rec.open {
		t.Fatal("recording should be closed after the transit split")
	}

	// The next dispatch writes the texture again: it reopens a recording and
	// transitions the texture from the pass's sampled state.
	dispatchOnce(t, enc, textureUses(storage, track.TextureUsesStorageWrite))

	cb, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if got, want := commandBufferIDs(t, cb), []int{0, 2, 1, 3}; !equalInts(got, want) {
		t.Fatalf("command buffer order = %v, want %v", got, want)
	}
	want := []string{"compute pass", "texture barrier", "dispatch"}
	if got := rec.log[3]; len(got) != len(want) || got[0] != want[0] || got[1] != want[1] || got[2] != want[2] {
		t.Errorf("recording 3 = %v, want %v", got, want)
	}
}

// Barriers between dispatches go straight into the compute pass's command
// buffer, before the dispatch that needs them.
func TestComputePass_BarrierBetweenDispatches(t *testing.T) {
	enc, rec, device := newPassUsageTestEncoder(t)
	storage := newPassUsageTestTexture(device, "storage")

	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		t.Fatalf("BeginComputePass: %v", err)
	}
	for _, usage := range []track.TextureUses{track.TextureUsesStorageWrite, track.TextureUsesStorageRead} {
		if err := pass.FlushDispatch([]*BindGroupUsages{textureUses(storage, usage)}, nil, track.BufferUsesNone); err != nil {
			t.Fatalf("FlushDispatch: %v", err)
		}
		pass.Dispatch(1, 1, 1)
	}
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}

	want := []string{"compute pass", "dispatch", "texture barrier", "dispatch"}
	got := rec.log[0]
	if len(got) != len(want) {
		t.Fatalf("log = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("log = %v, want %v", got, want)
		}
	}
}

// A compute pass reuses its dispatch scope and its transition and barrier
// lists for every dispatch: each dispatch must get exactly its own barriers,
// with nothing left over from a longer list of an earlier dispatch.
func TestComputePass_DispatchBarrierListsReused(t *testing.T) {
	enc, rec, device := newPassUsageTestEncoder(t)
	a := newPassUsageTestTexture(device, "a")
	b := newPassUsageTestTexture(device, "b")

	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		t.Fatalf("BeginComputePass: %v", err)
	}
	dispatches := [][]*BindGroupUsages{
		{textureUses(a, track.TextureUsesStorageWrite), textureUses(b, track.TextureUsesResource)},
		{textureUses(a, track.TextureUsesResource), textureUses(b, track.TextureUsesStorageWrite)},
		nil, // An empty dispatch must leave the preceding usage intact.
		{textureUses(a, track.TextureUsesStorageWrite)},
		{textureUses(a, track.TextureUsesStorageWrite)},
	}
	for _, groups := range dispatches {
		if err := pass.FlushDispatch(groups, nil, track.BufferUsesNone); err != nil {
			t.Fatalf("FlushDispatch: %v", err)
		}
		pass.Dispatch(1, 1, 1)
	}
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}

	wantLog := []string{"compute pass", "dispatch", "texture barrier", "dispatch", "dispatch", "texture barrier", "dispatch", "texture barrier", "dispatch"}
	if got := rec.log[0]; len(got) != len(wantLog) {
		t.Fatalf("log = %v, want %v", got, wantLog)
	}
	type barrier struct {
		name     string
		from, to gputypes.TextureUsage
	}
	storage, sampled := gputypes.TextureUsageStorageBinding, gputypes.TextureUsageTextureBinding
	want := []barrier{
		{"a", storage, sampled}, {"b", sampled, storage}, // dispatch 2
		{"a", sampled, storage}, // dispatch 4
		{"a", storage, storage}, // dispatch 5: storage writes are fenced
	}
	got := rec.texture[0]
	if len(got) != len(want) {
		t.Fatalf("texture barriers = %d, want %d: %+v", len(got), len(want), got)
	}
	for i, w := range want {
		g := barrier{got[i].Texture.(namedTexture).name, got[i].Usage.OldUsage, got[i].Usage.NewUsage}
		if g != w {
			t.Errorf("barrier %d = %+v, want %+v", i, g, w)
		}
	}
}

// Usages inside one dispatch must be compatible.
func TestComputePass_DispatchUsageConflict(t *testing.T) {
	enc, _, device := newPassUsageTestEncoder(t)
	storage := newPassUsageTestTexture(device, "storage")

	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		t.Fatalf("BeginComputePass: %v", err)
	}
	err = pass.FlushDispatch([]*BindGroupUsages{
		textureUses(storage, track.TextureUsesStorageWrite),
		textureUses(storage, track.TextureUsesResource),
	}, nil, track.BufferUsesNone)
	if err == nil {
		t.Fatal("expected a usage conflict between storage write and sampled")
	}
}

// A texture used as an attachment and bound for sampling in the same render
// pass is a usage conflict.
func TestRenderPass_AttachmentAndBindGroupConflict(t *testing.T) {
	enc, _, device := newPassUsageTestEncoder(t)
	target := newPassUsageTestTexture(device, "target")

	pass, err := enc.BeginRenderPass(&RenderPassDescriptor{
		ColorAttachments: []RenderPassColorAttachment{{
			View:    &TextureView{HAL: mockTextureView{}, Parent: target},
			LoadOp:  gputypes.LoadOpClear,
			StoreOp: gputypes.StoreOpStore,
		}},
	})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	err = pass.MergeBindGroup(textureUses(target, track.TextureUsesResource))
	var conflict *track.TextureUsageConflictError
	if !errors.As(err, &conflict) {
		t.Fatalf("MergeBindGroup = %v, want a usage conflict between color attachment and sampled", err)
	}
	if conflict.Label != "target" {
		t.Errorf("conflict label = %q, want the texture's, %q", conflict.Label, "target")
	}
}

// DiscardHAL returns the recordings a split already closed, so ResetAll can
// reclaim them.
func TestCoreCommandEncoder_DiscardHALReturnsClosedCommandBuffers(t *testing.T) {
	enc, _, device := newPassUsageTestEncoder(t)
	storage := newPassUsageTestTexture(device, "storage")

	dispatchOnce(t, enc, textureUses(storage, track.TextureUsesStorageWrite))
	pass, err := enc.BeginRenderPass(&RenderPassDescriptor{})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	if err := pass.MergeBindGroup(textureUses(storage, track.TextureUsesResource)); err != nil {
		t.Fatalf("MergeBindGroup: %v", err)
	}
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	if got := len(enc.DiscardHAL()); got != 3 {
		t.Errorf("closed command buffers = %d, want 3", got)
	}
}

// Standalone HAL encoders cannot begin another recording after EndEncoding,
// so render passes never split them.
func TestRenderPass_StandaloneEncoderDoesNotSplit(t *testing.T) {
	device := NewDevice(&mockHALDevice{}, &Adapter{}, gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")
	enc, err := device.CreateCommandEncoder("standalone")
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	storage := newPassUsageTestTexture(device, "storage")

	dispatchOnce(t, enc, textureUses(storage, track.TextureUsesStorageWrite))
	pass, err := enc.BeginRenderPass(&RenderPassDescriptor{})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	if err := pass.MergeBindGroup(textureUses(storage, track.TextureUsesResource)); err != nil {
		t.Fatalf("MergeBindGroup: %v", err)
	}
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	cb, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if enc.renderScope != nil || pass.scope != nil {
		t.Fatal("finished encoder or ended pass still holds render scratch")
	}
	if got := len(cb.HalBufferList()); got != 1 {
		t.Errorf("command buffers = %d, want 1", got)
	}
}

// TestRenderPassUsageScopeResolvesAttachments checks that a render pass's
// usage scope resolves the texture of each attachment through the
// descriptor's ResolveAttachmentTexture, so a subresource of an attachment's
// texture bound in the pass gets its barrier, and that a texture which is no
// attachment resolves to nothing.
func TestRenderPassUsageScopeResolvesAttachments(t *testing.T) {
	t.Parallel()
	device := NewDevice(&mockHALDevice{}, &Adapter{}, gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")
	target := newPassUsageTestTexture(device, "target")
	other := newPassUsageTestTexture(device, "other")
	resolved := namedTexture{name: "resolved"}
	view := &TextureView{Parent: target, Dimension: gputypes.TextureViewDimension2D, MipLevelCount: 1, ArrayLayerCount: 1}
	attachments, err := buildRenderPassAttachmentScope(&RenderPassDescriptor{
		ColorAttachments: []RenderPassColorAttachment{{View: view}},
		ResolveAttachmentTexture: func(attached *TextureView) hal.Texture {
			if attached == view {
				return resolved
			}
			return nil
		},
	})
	if err != nil {
		t.Fatalf("buildRenderPassAttachmentScope: %v", err)
	}
	scope := newRenderPassUsageScope(attachments)
	guard := device.snatchLock.Read()
	defer guard.Release()

	index := target.TrackingData().Index()
	if got := scope.resolveTexture(index, guard); got != resolved {
		t.Errorf("pass scope resolves the attachment's texture to %v, want the descriptor's", got)
	}
	if got := attachments.resolveTexture(index, guard); got != resolved {
		t.Errorf("attachment scope resolves the attachment's texture to %v, want the descriptor's", got)
	}
	if got := attachments.resolveTexture(other.TrackingData().Index(), guard); got != nil {
		t.Errorf("a texture that is no attachment resolves to %v, want nil", got)
	}
}

// TestRenderPassUsageScopeResolvesManyAttachments checks attachment lookup
// for a pass with more attachment textures than the scope keeps inline: each
// texture resolves to its own attachment view's HAL texture, the first view
// of a texture used twice wins, and other textures resolve to nothing.
func TestRenderPassUsageScopeResolvesManyAttachments(t *testing.T) {
	t.Parallel()
	device := NewDevice(&mockHALDevice{}, &Adapter{}, gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")
	viewOf := func(texture *Texture) *TextureView {
		return &TextureView{Parent: texture, Dimension: gputypes.TextureViewDimension2D, MipLevelCount: 1, ArrayLayerCount: 1}
	}
	const n = 6
	resolved := make(map[*TextureView]hal.Texture)
	var desc RenderPassDescriptor
	var textures []*Texture
	for i := 0; i < n; i++ {
		color := newPassUsageTestTexture(device, fmt.Sprintf("color%d", i))
		target := newPassUsageTestTexture(device, fmt.Sprintf("resolve%d", i))
		textures = append(textures, color, target)
		ca := RenderPassColorAttachment{View: viewOf(color), ResolveTarget: viewOf(target)}
		resolved[ca.View] = namedTexture{name: color.Label()}
		resolved[ca.ResolveTarget] = namedTexture{name: target.Label()}
		desc.ColorAttachments = append(desc.ColorAttachments, ca)
	}
	desc.ResolveAttachmentTexture = func(view *TextureView) hal.Texture { return resolved[view] }
	attachments, err := buildRenderPassAttachmentScope(&desc)
	if err != nil {
		t.Fatalf("buildRenderPassAttachmentScope: %v", err)
	}
	scope := newRenderPassUsageScope(attachments)
	guard := device.snatchLock.Read()
	defer guard.Release()

	for _, texture := range textures {
		want := namedTexture{name: texture.Label()}
		if got := scope.resolveTexture(texture.TrackingData().Index(), guard); got != want {
			t.Errorf("texture %s resolves to %v, want %v", texture.Label(), got, want)
		}
	}
	other := newPassUsageTestTexture(device, "other")
	if got := scope.resolveTexture(other.TrackingData().Index(), guard); got != nil {
		t.Errorf("a texture that is no attachment resolves to %v, want nil", got)
	}
	scope.release()
	if attachments.resolveView != nil || len(attachments.views) != 0 {
		t.Fatal("attachment references survived release")
	}
	for _, entry := range attachments.viewsBuf {
		if entry.view != nil {
			t.Fatal("inline attachment survived slice growth and release")
		}
	}
}

func TestComputePassReleasesDispatchScope(t *testing.T) {
	enc, rec, device := newPassUsageTestEncoder(t)
	storage := newPassUsageTestTexture(device, "shared")
	for i, usage := range []track.TextureUses{track.TextureUsesStorageWrite, track.TextureUsesResource} {
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatal(err)
		}
		if pass.dispatchScope == nil || len(pass.dispatchScope.textureRefs) != 0 || len(pass.dispatchScope.bufferRefs) != 0 {
			t.Fatal("expected fresh dispatch scope")
		}
		if err := pass.FlushDispatch([]*BindGroupUsages{textureUses(storage, usage)}, nil, track.BufferUsesNone); err != nil {
			t.Fatal(err)
		}
		pass.Dispatch(1, 1, 1)
		if err := pass.End(); err != nil {
			t.Fatal(err)
		}
		if pass.dispatchScope != nil {
			t.Fatalf("pass %d kept returned scratch", i)
		}
		if err := pass.End(); err != nil {
			t.Fatal(err)
		}
	}
	if got := len(rec.texture[0]); got != 1 {
		t.Fatalf("got %d cross-pass transitions, want 1", got)
	}
}

func BenchmarkFlushEmptyDispatch(b *testing.B) {
	enc, _, device := newPassUsageTestEncoder(b)
	defer device.Destroy()
	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if err := pass.FlushDispatch(nil, nil, track.BufferUsesNone); err != nil {
			b.Fatal(err)
		}
	}
	if err := pass.End(); err != nil {
		b.Fatal(err)
	}
}

func TestRepeatDispatchFencesWritesAndReplacesScope(t *testing.T) {
	enc, rec, device := newPassUsageTestEncoder(t)
	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"first", "second"} {
		tex := newPassUsageTestTexture(device, name)
		group := textureUses(tex, track.TextureUsesStorageWrite)
		if err := pass.FlushDispatch([]*BindGroupUsages{group}, nil, track.BufferUsesNone); err != nil {
			t.Fatal(err)
		}
		pass.Dispatch(1, 1, 1)
		if err := pass.RepeatDispatch(); err != nil {
			t.Fatal(err)
		}
		pass.Dispatch(1, 1, 1)
	}
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	if err := pass.RepeatDispatch(); err != nil {
		t.Fatal(err)
	}
	got := rec.texture[0]
	if len(got) != 2 || got[0].Texture.(namedTexture).name != "first" || got[1].Texture.(namedTexture).name != "second" {
		t.Fatalf("unexpected storage write barriers: %+v", got)
	}
}

func BenchmarkRenderPassEncoderCycle(b *testing.B) {
	device := NewDevice(&mockHALDevice{}, &Adapter{}, gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")
	uses := textureUses(newPassUsageTestTexture(device, "sampled"), track.TextureUsesResource)
	b.ReportAllocs()
	for b.Loop() {
		enc, err := device.CreateCommandEncoder("cycle")
		if err != nil {
			b.Fatal(err)
		}
		pass, err := enc.BeginRenderPass(&RenderPassDescriptor{})
		if err != nil {
			b.Fatal(err)
		}
		if err := pass.MergeBindGroup(uses); err != nil {
			b.Fatal(err)
		}
		if err := pass.End(); err != nil {
			b.Fatal(err)
		}
		cb, err := enc.Finish()
		if err != nil {
			b.Fatal(err)
		}
		cb.ReleaseTrackers()
	}
}

func BenchmarkPassUniformReuse(b *testing.B) {
	device := NewDevice(&mockHALDevice{}, &Adapter{}, 0, gputypes.DefaultLimits(), "TestDevice")
	var buffers [16]*Buffer
	for i := range buffers {
		buffers[i] = NewBuffer(mockBuffer{}, device, gputypes.BufferUsageUniform, 16, "uniform")
	}
	scope := newPassUsageScope()
	b.ReportAllocs()
	for b.Loop() {
		scope.clear()
		for i := range 1024 {
			if err := scope.addBuffer(buffers[i%len(buffers)], track.BufferUsesUniform); err != nil {
				b.Fatal(err)
			}
		}
	}
	if len(scope.bufferRefs) != len(buffers) {
		b.Fatal("expected one reference per uniform")
	}
}

func TestPassBufferMergeAndReuse(t *testing.T) {
	device := NewDevice(&mockHALDevice{}, &Adapter{}, 0, gputypes.DefaultLimits(), "TestDevice")
	buf := NewBuffer(mockBuffer{}, device, gputypes.BufferUsageUniform, 16, "uniform")
	idx := buf.TrackingData().Index()
	s := newPassUsageScope()
	for _, usage := range []track.BufferUses{track.BufferUsesNone, track.BufferUsesUniform, track.BufferUsesUniform, track.BufferUsesVertex} {
		if err := s.addBuffer(buf, usage); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.addBuffer(buf, track.BufferUsesStorageWrite); err == nil {
		t.Fatal("expected conflicting storage write")
	}
	if len(s.bufferRefs) != 1 || s.bufferRefs[0] != buf || s.buffers.GetUsage(idx) != track.BufferUsesUniform|track.BufferUsesVertex {
		t.Fatal("read-only merge or reference tracking failed")
	}
	s.clear()
	for range 2 {
		if err := s.addBuffer(buf, track.BufferUsesStorageWrite); err != nil {
			t.Fatal(err)
		}
	}
	if len(s.bufferRefs) != 1 || s.buffers.GetUsage(idx) != track.BufferUsesStorageWrite {
		t.Fatal("stale state after clearing scope")
	}
}

func TestIndirectDrawUsageSurvivesArgumentAndCountChanges(t *testing.T) {
	enc, _, device := newPassUsageTestEncoder(t)
	a := NewBuffer(mockBuffer{}, device, gputypes.BufferUsageIndirect, 256, "a")
	b := NewBuffer(mockBuffer{}, device, gputypes.BufferUsageIndirect, 256, "b")
	pass := &CoreRenderPassEncoder{encoder: enc, scope: newPassUsageScope()}
	pass.recordIndirectUsage("DrawIndirect", a)
	pass.recordIndirectUsage("DrawIndexedIndirect", a)
	pass.recordIndirectUsage("DrawIndirectCount", a, b)
	pass.recordIndirectUsage("DrawIndexedIndirectCount", b, a)
	if len(pass.scope.bufferRefs) != 2 {
		t.Fatalf("got %d distinct references, want 2", len(pass.scope.bufferRefs))
	}
	for _, buf := range []*Buffer{a, b} {
		if got := pass.scope.buffers.GetUsage(buf.TrackingData().Index()); got != track.BufferUsesIndirect {
			t.Fatalf("got usage %v, want indirect", got)
		}
		if err := pass.recordBufferUsage(buf, track.BufferUsesStorageWrite); err == nil {
			t.Fatal("a storage write after an indirect read must still conflict")
		}
	}
}

func BenchmarkRepeatedIndirectUsage(b *testing.B) {
	enc, _, device := newPassUsageTestEncoder(b)
	args := NewBuffer(mockBuffer{}, device, gputypes.BufferUsageIndirect, 20480, "args")
	pass := &CoreRenderPassEncoder{encoder: enc, scope: newPassUsageScope()}
	b.ReportAllocs()
	for b.Loop() {
		pass.recordIndirectUsage("DrawIndexedIndirect", args)
	}
}
