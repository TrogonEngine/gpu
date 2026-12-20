//go:build !(js && wasm)

package core

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// The marker HAL types below record the debug and occlusion commands that
// reach the backend, in order, in one log shared by the encoder and its
// passes.

type markerLog struct{ entries []string }

func (l *markerLog) add(s string) { l.entries = append(l.entries, s) }

type markerRenderPass struct {
	mockRenderPassEncoder
	log *markerLog
}

func (p *markerRenderPass) BeginDebugMarker(label string)  { p.log.add("pass push " + label) }
func (p *markerRenderPass) EndDebugMarker()                { p.log.add("pass pop") }
func (p *markerRenderPass) InsertDebugMarker(label string) { p.log.add("pass insert " + label) }
func (p *markerRenderPass) BeginOcclusionQuery(index uint32) {
	p.log.add("begin occlusion " + string(rune('0'+index)))
}
func (p *markerRenderPass) EndOcclusionQuery(index uint32) {
	p.log.add("end occlusion " + string(rune('0'+index)))
}

type markerComputePass struct {
	mockComputePassEncoder
	log *markerLog
}

func (p *markerComputePass) BeginDebugMarker(label string)  { p.log.add("compute push " + label) }
func (p *markerComputePass) EndDebugMarker()                { p.log.add("compute pop") }
func (p *markerComputePass) InsertDebugMarker(label string) { p.log.add("compute insert " + label) }

type markerEncoder struct {
	mockCommandEncoder
	log  *markerLog
	desc *hal.RenderPassDescriptor
}

func (e *markerEncoder) BeginDebugMarker(label string)  { e.log.add("push " + label) }
func (e *markerEncoder) EndDebugMarker()                { e.log.add("pop") }
func (e *markerEncoder) InsertDebugMarker(label string) { e.log.add("insert " + label) }
func (e *markerEncoder) BeginRenderPass(desc *hal.RenderPassDescriptor) hal.RenderPassEncoder {
	e.desc = desc
	return &markerRenderPass{log: e.log}
}
func (e *markerEncoder) BeginComputePass(_ *hal.ComputePassDescriptor) hal.ComputePassEncoder {
	return &markerComputePass{log: e.log}
}

type markerDevice struct {
	mockHALDevice
	log *markerLog
	enc *markerEncoder
}

func (d *markerDevice) CreateCommandEncoder(_ *hal.CommandEncoderDescriptor) (hal.CommandEncoder, error) {
	d.enc = &markerEncoder{log: d.log}
	return d.enc, nil
}

// newMarkerEncoder returns a command encoder whose backend commands go to
// the returned log.
func newMarkerEncoder(t *testing.T) (*CoreCommandEncoder, *Device, *markerDevice) {
	t.Helper()
	hd := &markerDevice{log: &markerLog{}}
	device := NewDevice(hd, &Adapter{}, gputypes.Features(0), gputypes.DefaultLimits(), "markers")
	encoder, err := device.CreateCommandEncoder("markers")
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	return encoder, device, hd
}

func TestCommandEncoderDebugGroups(t *testing.T) {
	encoder, _, hd := newMarkerEncoder(t)
	encoder.PushDebugGroup("frame")
	encoder.InsertDebugMarker("upload")
	encoder.PushDebugGroup("inner")
	encoder.PopDebugGroup()
	encoder.PopDebugGroup()
	if _, err := encoder.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
	want := []string{"push frame", "insert upload", "push inner", "pop", "pop"}
	if !slices.Equal(hd.log.entries, want) {
		t.Fatalf("backend got %q, want %q", hd.log.entries, want)
	}
}

func TestCommandEncoderDebugGroupUnderflow(t *testing.T) {
	encoder, _, hd := newMarkerEncoder(t)
	encoder.PopDebugGroup()
	if len(hd.log.entries) != 0 {
		t.Fatalf("an unmatched pop reached the backend: %q", hd.log.entries)
	}
	if !errors.Is(encoder.Error(), ErrDebugGroupUnderflow) {
		t.Fatalf("Error() = %v, want ErrDebugGroupUnderflow", encoder.Error())
	}
	if _, err := encoder.Finish(); err == nil {
		t.Fatal("Finish of an invalid encoder succeeded")
	}
}

func TestCommandEncoderFinishWithOpenGroup(t *testing.T) {
	encoder, _, _ := newMarkerEncoder(t)
	encoder.PushDebugGroup("open")
	_, err := encoder.Finish()
	if !errors.Is(err, ErrDebugGroupOpen) {
		t.Fatalf("Finish = %v, want ErrDebugGroupOpen", err)
	}
}

func TestCommandEncoderDebugGroupWhilePassOpen(t *testing.T) {
	encoder, _, hd := newMarkerEncoder(t)
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{Label: "pass"})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	encoder.PushDebugGroup("locked")
	if slices.Contains(hd.log.entries, "push locked") {
		t.Fatal("a push on a locked encoder reached the backend")
	}
	_ = pass.End()
	if encoder.Error() == nil {
		t.Fatal("a push while a pass is open did not invalidate the encoder")
	}
}

func TestRenderPassDebugGroups(t *testing.T) {
	encoder, _, hd := newMarkerEncoder(t)
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{Label: "pass"})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	pass.PushDebugGroup("draws")
	pass.InsertDebugMarker("draw 0")
	pass.PopDebugGroup()
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	// Commands after End are ignored.
	pass.PushDebugGroup("late")
	pass.PopDebugGroup()
	pass.InsertDebugMarker("late")
	want := []string{"pass push draws", "pass insert draw 0", "pass pop"}
	if !slices.Equal(hd.log.entries, want) {
		t.Fatalf("backend got %q, want %q", hd.log.entries, want)
	}
	if _, err := encoder.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
}

func TestRenderPassDebugGroupUnbalanced(t *testing.T) {
	t.Run("underflow", func(t *testing.T) {
		encoder, _, hd := newMarkerEncoder(t)
		pass, _ := encoder.BeginRenderPass(&RenderPassDescriptor{})
		pass.PopDebugGroup()
		_ = pass.End()
		if slices.Contains(hd.log.entries, "pass pop") {
			t.Fatal("an unmatched pop reached the backend")
		}
		if !errors.Is(encoder.Error(), ErrDebugGroupUnderflow) {
			t.Fatalf("Error() = %v, want ErrDebugGroupUnderflow", encoder.Error())
		}
	})
	t.Run("open at end", func(t *testing.T) {
		encoder, _, hd := newMarkerEncoder(t)
		pass, _ := encoder.BeginRenderPass(&RenderPassDescriptor{})
		pass.PushDebugGroup("a")
		pass.PushDebugGroup("b")
		err := pass.End()
		if !errors.Is(err, ErrDebugGroupOpen) {
			t.Fatalf("End = %v, want ErrDebugGroupOpen", err)
		}
		// The backend's groups are closed, so its encoder stays balanced.
		want := []string{"pass push a", "pass push b", "pass pop", "pass pop"}
		if !slices.Equal(hd.log.entries, want) {
			t.Fatalf("backend got %q, want %q", hd.log.entries, want)
		}
		if !errors.Is(encoder.Error(), ErrDebugGroupOpen) {
			t.Fatalf("Error() = %v, want ErrDebugGroupOpen", encoder.Error())
		}
	})
}

func TestComputePassDebugGroups(t *testing.T) {
	encoder, _, hd := newMarkerEncoder(t)
	pass, err := encoder.BeginComputePass(&CoreComputePassDescriptor{Label: "compute"})
	if err != nil {
		t.Fatalf("BeginComputePass: %v", err)
	}
	pass.PushDebugGroup("dispatches")
	pass.InsertDebugMarker("d0")
	pass.PopDebugGroup()
	pass.PopDebugGroup() // underflow: invalidates the encoder
	_ = pass.End()
	pass.PushDebugGroup("late")
	pass.PopDebugGroup()
	pass.InsertDebugMarker("late")
	want := []string{"compute push dispatches", "compute insert d0", "compute pop"}
	if !slices.Equal(hd.log.entries, want) {
		t.Fatalf("backend got %q, want %q", hd.log.entries, want)
	}
	if !errors.Is(encoder.Error(), ErrDebugGroupUnderflow) {
		t.Fatalf("Error() = %v, want ErrDebugGroupUnderflow", encoder.Error())
	}
}

func TestComputePassOpenGroupAtEnd(t *testing.T) {
	encoder, _, hd := newMarkerEncoder(t)
	pass, _ := encoder.BeginComputePass(&CoreComputePassDescriptor{})
	pass.PushDebugGroup("open")
	if err := pass.End(); !errors.Is(err, ErrDebugGroupOpen) {
		t.Fatalf("End = %v, want ErrDebugGroupOpen", err)
	}
	want := []string{"compute push open", "compute pop"}
	if !slices.Equal(hd.log.entries, want) {
		t.Fatalf("backend got %q, want %q", hd.log.entries, want)
	}
}

func TestValidateOcclusionQuerySet(t *testing.T) {
	device := NewDevice(&mockHALDevice{}, &Adapter{}, 0, gputypes.DefaultLimits(), "occlusion")
	other := NewDevice(&mockHALDevice{}, &Adapter{}, 0, gputypes.DefaultLimits(), "other")
	live := NewQuerySet(mockQuerySet{}, device, hal.QueryTypeOcclusion, 4, "live")
	defer live.Destroy()
	timestamps := NewQuerySet(mockQuerySet{}, device, hal.QueryTypeTimestamp, 4, "timestamps")
	defer timestamps.Destroy()
	destroyed := NewQuerySet(mockQuerySet{}, device, hal.QueryTypeOcclusion, 4, "destroyed")
	destroyed.Destroy()
	tests := []struct {
		name    string
		device  *Device
		set     *QuerySet
		wantErr string
	}{
		{name: "valid", device: device, set: live},
		{name: "destroyed", device: device, set: destroyed, wantErr: "destroyed"},
		{name: "other device", device: other, set: live, wantErr: "another device"},
		{name: "timestamp set", device: device, set: timestamps, wantErr: "not an occlusion"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidateOcclusionQuerySet(tt.device, tt.set, "BeginRenderPass")
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("err = %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("err = %v, want it to mention %q", err, tt.wantErr)
			}
		})
	}
}

func TestBeginRenderPassOcclusionQuerySet(t *testing.T) {
	encoder, device, hd := newMarkerEncoder(t)
	raw := mockQuerySet{}
	set := NewQuerySet(raw, device, hal.QueryTypeOcclusion, 4, "occlusion")
	defer set.Destroy()
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{OcclusionQuerySet: set})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	if pass.OcclusionQuerySet() != set {
		t.Fatal("OcclusionQuerySet() is not the descriptor's set")
	}
	if hd.enc.desc == nil || hd.enc.desc.OcclusionQuerySet != raw {
		t.Fatalf("the backend descriptor's OcclusionQuerySet = %v, want the set's raw query set", hd.enc.desc)
	}
	_ = pass.End()

	timestamps := NewQuerySet(mockQuerySet{}, device, hal.QueryTypeTimestamp, 4, "timestamps")
	defer timestamps.Destroy()
	encoder2, err := device.CreateCommandEncoder("bad")
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	if _, err := encoder2.BeginRenderPass(&RenderPassDescriptor{OcclusionQuerySet: timestamps}); err == nil {
		t.Fatal("BeginRenderPass accepted a timestamp set as occlusionQuerySet")
	}
}

func TestOcclusionQueries(t *testing.T) {
	encoder, device, hd := newMarkerEncoder(t)
	set := NewQuerySet(mockQuerySet{}, device, hal.QueryTypeOcclusion, 4, "occlusion")
	defer set.Destroy()
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{OcclusionQuerySet: set})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	pass.BeginOcclusionQuery(0)
	pass.EndOcclusionQuery()
	pass.BeginOcclusionQuery(3)
	pass.EndOcclusionQuery()
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	pass.BeginOcclusionQuery(1) // after End: ignored
	pass.EndOcclusionQuery()
	want := []string{"begin occlusion 0", "end occlusion 0", "begin occlusion 3", "end occlusion 3"}
	if !slices.Equal(hd.log.entries, want) {
		t.Fatalf("backend got %q, want %q", hd.log.entries, want)
	}
	if _, err := encoder.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
}

func TestOcclusionQueryValidation(t *testing.T) {
	tests := []struct {
		name    string
		noSet   bool
		run     func(p *CoreRenderPassEncoder)
		backend []string
	}{
		{
			name:  "no occlusion query set",
			noSet: true,
			run:   func(p *CoreRenderPassEncoder) { p.BeginOcclusionQuery(0) },
		},
		{
			name: "index out of range",
			run:  func(p *CoreRenderPassEncoder) { p.BeginOcclusionQuery(4) },
		},
		{
			name: "nested",
			run: func(p *CoreRenderPassEncoder) {
				p.BeginOcclusionQuery(0)
				p.BeginOcclusionQuery(1)
				p.EndOcclusionQuery()
			},
			backend: []string{"begin occlusion 0", "end occlusion 0"},
		},
		{
			name: "index used twice",
			run: func(p *CoreRenderPassEncoder) {
				p.BeginOcclusionQuery(2)
				p.EndOcclusionQuery()
				p.BeginOcclusionQuery(2)
			},
			backend: []string{"begin occlusion 2", "end occlusion 2"},
		},
		{
			name: "end without begin",
			run:  func(p *CoreRenderPassEncoder) { p.EndOcclusionQuery() },
		},
		{
			name: "active at pass end",
			run:  func(p *CoreRenderPassEncoder) { p.BeginOcclusionQuery(1) },
			// End closes the query on the backend.
			backend: []string{"begin occlusion 1", "end occlusion 1"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			encoder, device, hd := newMarkerEncoder(t)
			desc := &RenderPassDescriptor{}
			if !tt.noSet {
				set := NewQuerySet(mockQuerySet{}, device, hal.QueryTypeOcclusion, 4, "occlusion")
				defer set.Destroy()
				desc.OcclusionQuerySet = set
			}
			pass, err := encoder.BeginRenderPass(desc)
			if err != nil {
				t.Fatalf("BeginRenderPass: %v", err)
			}
			tt.run(pass)
			_ = pass.End()
			if !errors.Is(encoder.Error(), ErrOcclusionQuery) {
				t.Fatalf("Error() = %v, want ErrOcclusionQuery", encoder.Error())
			}
			if !slices.Equal(hd.log.entries, tt.backend) {
				t.Fatalf("backend got %q, want %q", hd.log.entries, tt.backend)
			}
		})
	}
}

// Each pass has its own query use: a later pass may write the queries an
// earlier pass wrote.
func TestOcclusionQueryPerPass(t *testing.T) {
	encoder, device, _ := newMarkerEncoder(t)
	set := NewQuerySet(mockQuerySet{}, device, hal.QueryTypeOcclusion, 70, "occlusion")
	defer set.Destroy()
	for range 2 {
		pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{OcclusionQuerySet: set})
		if err != nil {
			t.Fatalf("BeginRenderPass: %v", err)
		}
		for _, i := range []uint32{0, 63, 64, 69} {
			pass.BeginOcclusionQuery(i)
			pass.EndOcclusionQuery()
		}
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
	}
	if _, err := encoder.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
}

func TestConvertRenderPassDescriptorOcclusion(t *testing.T) {
	device := NewDevice(&mockHALDevice{}, &Adapter{}, 0, gputypes.DefaultLimits(), "occlusion")
	raw := mockQuerySet{}
	set := NewQuerySet(raw, device, hal.QueryTypeOcclusion, 4, "occlusion")
	encoder := &CoreCommandEncoder{device: device}
	got := encoder.convertRenderPassDescriptor(&RenderPassDescriptor{OcclusionQuerySet: set})
	if got.OcclusionQuerySet != raw {
		t.Fatalf("OcclusionQuerySet = %v, want the raw set", got.OcclusionQuerySet)
	}
	if got := encoder.convertRenderPassDescriptor(&RenderPassDescriptor{}); got.OcclusionQuerySet != nil {
		t.Fatalf("OcclusionQuerySet = %v, want nil", got.OcclusionQuerySet)
	}
	set.Destroy()
	if got := encoder.convertRenderPassDescriptor(&RenderPassDescriptor{OcclusionQuerySet: set}); got.OcclusionQuerySet != nil {
		t.Fatalf("OcclusionQuerySet of a destroyed set = %v, want nil", got.OcclusionQuerySet)
	}
}

// An indirect dispatch validation ends the HAL compute pass in the middle of
// the user's pass and continues it in another: the open groups end on the
// first and open again, in order, on the second.
func TestComputePassDebugGroupsAcrossHALPasses(t *testing.T) {
	encoder, _, hd := newMarkerEncoder(t)
	pass, err := encoder.BeginComputePass(&CoreComputePassDescriptor{})
	if err != nil {
		t.Fatalf("BeginComputePass: %v", err)
	}
	pass.PushDebugGroup("outer")
	pass.PushDebugGroup("inner")
	pass.PopDebugGroup()
	pass.PushDebugGroup("second")
	pass.SuspendDebugGroups()
	next := &markerComputePass{log: hd.log}
	hd.log.add("-- split --")
	pass.ResumeDebugGroups(next)
	pass.ReplaceRawPass(next)
	pass.PopDebugGroup()
	pass.PopDebugGroup()
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	want := []string{
		"compute push outer", "compute push inner", "compute pop", "compute push second",
		"compute pop", "compute pop", "-- split --", "compute push outer", "compute push second",
		"compute pop", "compute pop",
	}
	if !slices.Equal(hd.log.entries, want) {
		t.Fatalf("backend got %q, want %q", hd.log.entries, want)
	}
	// Without a HAL pass there is nothing to close or open.
	(&CoreComputePassEncoder{debugLabels: []string{"x"}}).SuspendDebugGroups()
	pass.ResumeDebugGroups(nil)
}
