//go:build js && wasm

package browser

import (
	"sync/atomic"
	"syscall/js"
)

// One slot per combination of absent, load and clear for color and depth.
// The browser consumes the descriptor synchronously in beginRenderPass.
type passScratch [3][3]passSlot

type passSlot struct {
	busy                      atomic.Bool
	desc, color, clear, depth js.Value
}

// WrapCommandEncoder shares the device's scratch across short-lived encoders.
func (d *Device) WrapCommandEncoder(ref js.Value) *CommandEncoder {
	return &CommandEncoder{ref_: ref, passes: &d.passes}
}

func passMode(load string) int {
	switch load {
	case "load":
		return 1
	case "clear":
		return 2
	default:
		return 0
	}
}

func (p *passScratch) slot(colors []RenderPassColorAttachmentJS, depth *RenderPassDepthStencilAttachmentJS) *passSlot {
	if p == nil || len(colors) > 1 {
		return nil
	}
	var c, d int
	if len(colors) == 1 {
		a := &colors[0]
		c = passMode(a.LoadOp)
		if c == 0 || a.StoreOp != "store" || a.DepthSlice != nil || !a.ResolveTarget.IsUndefined() {
			return nil
		}
	}
	if depth != nil {
		d = passMode(depth.DepthLoadOp)
		if d == 0 || depth.DepthStoreOp != "store" || depth.DepthReadOnly ||
			depth.StencilReadOnly || depth.StencilLoadOp != "" || depth.StencilStoreOp != "" {
			return nil
		}
	}
	if c == 0 && d == 0 {
		return nil
	}
	return &p[c][d]
}

// BeginPass reuses plain attachment dictionaries. Complex and nested passes
// retain the original conversion path and never see another call's scratch.
func (e *CommandEncoder) BeginPass(label string, colors []RenderPassColorAttachmentJS, depth *RenderPassDepthStencilAttachmentJS) *RenderPassEncoder {
	s := e.passes.slot(colors, depth)
	if s == nil || !s.busy.CompareAndSwap(false, true) {
		return e.BeginRenderPass(BuildRenderPassDescriptor(label, colors, depth))
	}
	defer s.release()
	if s.desc.IsUndefined() {
		s.desc = BuildRenderPassDescriptor(label, colors, depth)
		if len(colors) != 0 {
			s.color = s.desc.Get("colorAttachments").Index(0)
			s.clear = s.color.Get("clearValue")
		}
		s.depth = s.desc.Get("depthStencilAttachment")
	} else {
		s.desc.Set("label", label)
		if len(colors) != 0 {
			a := &colors[0]
			s.color.Set("view", a.View)
			if !s.clear.IsUndefined() {
				s.clear.Set("r", a.ClearR)
				s.clear.Set("g", a.ClearG)
				s.clear.Set("b", a.ClearB)
				s.clear.Set("a", a.ClearA)
			}
		}
		if depth != nil {
			s.depth.Set("view", depth.View)
			if depth.DepthLoadOp == "clear" {
				s.depth.Set("depthClearValue", depth.DepthClearValue)
			}
		}
	}
	return e.BeginRenderPass(s.desc)
}

func (s *passSlot) release() {
	// A long-lived device must not pin textures from a previous frame.
	if !s.color.IsUndefined() {
		s.color.Set("view", js.Undefined())
	}
	if !s.depth.IsUndefined() {
		s.depth.Set("view", js.Undefined())
	}
	s.busy.Store(false)
}
