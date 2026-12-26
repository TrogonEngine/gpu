package xefg

import (
	"errors"
	"slices"
	"testing"
	"unsafe"
)

type timeline struct {
	markers         []uint32
	id, reset       uint32
	enabled, closed bool
	fail            error
}

func (t *timeline) enable(b bool) error   { t.enabled = b; return nil }
func (t *timeline) sleep(id uint32) error { t.id = id; return nil }
func (t *timeline) mark(id, m uint32) error {
	if id != t.id {
		return errors.New("marker id")
	}
	t.markers = append(t.markers, m)
	return nil
}
func (t *timeline) presentID(id uint32) error {
	if id != t.id {
		return errors.New("present id")
	}
	return nil
}
func (t *timeline) tag(id uint32, _ uintptr, in Inputs) error {
	if id != t.id {
		return errors.New("tag id")
	}
	t.reset = in.Reset
	return t.fail
}
func (t *timeline) status() (Status, error) { return Status{Frames: 2, Enabled: 1}, nil }
func (t *timeline) close() error            { t.closed = true; return nil }

func TestFrameTimeline(t *testing.T) {
	if unsafe.Sizeof(Constants{}) != 152 || unsafe.Sizeof(Status{}) != 12 {
		t.Fatal("XeSS-FG SDK layout")
	}
	api := &timeline{}
	s := Session{device: 7, api: api}
	in := Inputs{Width: 640, Height: 384, RenderWidth: 320, RenderHeight: 192, HUDLess: 1, Depth: 2, Motion: 3}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	if s.Tag(7, 1, in) == nil || s.EndSimulation() == nil {
		t.Fatal("out-of-order frame accepted")
	}
	for i := range 2 {
		api.markers = nil
		check(s.BeginFrame())
		check(s.EndSimulation())
		if s.Tag(8, 1, in) == nil {
			t.Fatal("wrong device")
		}
		check(s.Tag(7, 1, in))
		if api.reset != uint32(1-i) {
			t.Fatal("history reset", api.reset)
		}
		check(s.BeforePresent())
		if !api.enabled || api.id != uint32(i+1) {
			t.Fatal("present")
		}
		check(s.AfterPresent(true))
		if s.Status().Frames != 2 || !slices.Equal(api.markers, []uint32{0, 1, 2, 3, 4, 5}) {
			t.Fatal("timeline", api.markers)
		}
	}
	check(s.BeginFrame())
	check(s.EndSimulation())
	check(s.BeforePresent())
	if api.enabled {
		t.Fatal("stale presentation")
	}
	check(s.BeginFrame())
	check(s.EndSimulation())
	api.fail = errors.New("copy failed")
	if !errors.Is(s.Tag(7, 1, in), api.fail) {
		t.Fatal("failed tag")
	}
	check(s.Abort())
	api.fail = nil
	check(s.BeginFrame())
	check(s.EndSimulation())
	check(s.Tag(7, 1, in))
	if api.reset != 1 {
		t.Fatal("stale history after missing frame")
	}
	check(s.BeforePresent())
	check(s.AfterPresent(false))
	if api.enabled {
		t.Fatal("still enabled after failed present")
	}
	check(s.Close())
	check(s.Close())
	if !api.closed || s.BeginFrame() == nil {
		t.Fatal("closed session")
	}
}
