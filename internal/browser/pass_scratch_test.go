//go:build js && wasm

package browser

import (
	"syscall/js"
	"testing"
)

func TestPassScratch(t *testing.T) {
	dev := &Device{}
	ref := newJSObject()
	e := dev.WrapCommandEncoder(ref)
	var first js.Value
	outer := []RenderPassColorAttachmentJS{{View: newJSObject(), LoadOp: "clear", StoreOp: "store", ClearR: 0.25}}
	inner := []RenderPassColorAttachmentJS{{View: newJSObject(), LoadOp: "clear", StoreOp: "store", ClearR: 0.75}}
	d := &RenderPassDepthStencilAttachmentJS{View: newJSObject(), DepthLoadOp: "clear", DepthStoreOp: "store", DepthClearValue: 1}
	n := 0
	begin := js.FuncOf(func(_ js.Value, args []js.Value) any {
		desc := args[0]
		c := desc.Get("colorAttachments").Index(0)
		z := desc.Get("depthStencilAttachment")
		n++
		switch n {
		case 1:
			first = desc
			e.BeginPass("inner", inner, d)
			if !c.Get("view").Equal(outer[0].View) || desc.Get("label").String() != "outer" || c.Get("clearValue").Get("r").Float() != 0.25 {
				t.Error("nested call modified active descriptor")
			}
		case 2:
			if first.Equal(desc) || !c.Get("view").Equal(inner[0].View) {
				t.Error("nested descriptor reused")
			}
		case 3:
			if !first.Equal(desc) || !c.Get("view").Equal(inner[0].View) || c.Get("clearValue").Get("r").Float() != 0.75 ||
				!z.Get("view").Equal(d.View) || z.Get("depthClearValue").Float() != 0.5 || desc.Get("label").String() != "" {
				t.Error("descriptor not refreshed or shared across encoders")
			}
		}
		return nil
	})
	defer begin.Release()
	ref.Set("beginRenderPass", begin)
	e.BeginPass("outer", outer, d)
	d.View = newJSObject()
	d.DepthClearValue = .5
	dev.WrapCommandEncoder(ref).BeginPass("", inner, d)
	if n != 3 || !first.Get("colorAttachments").Index(0).Get("view").IsUndefined() || !first.Get("depthStencilAttachment").Get("view").IsUndefined() {
		t.Fatal("scratch retained an attachment")
	}
}

func TestPassScratchShape(t *testing.T) {
	var p passScratch
	c := RenderPassColorAttachmentJS{LoadOp: "load", StoreOp: "store"}
	d := RenderPassDepthStencilAttachmentJS{DepthLoadOp: "clear", DepthStoreOp: "store"}
	cs := []RenderPassColorAttachmentJS{c}
	if p.slot(cs, nil) == nil || p.slot(nil, &d) == nil || p.slot(cs, &d) == nil || p.slot(cs, nil) == p.slot(cs, &d) {
		t.Fatal("missing distinct slots for simple passes")
	}
	cs[0].LoadOp = "clear"
	if p.slot(cs, nil) == p.slot([]RenderPassColorAttachmentJS{c}, nil) {
		t.Fatal("load reused a clear descriptor")
	}
	slice := uint32(0)
	cs[0].DepthSlice = &slice
	if p.slot(cs, nil) != nil || p.slot([]RenderPassColorAttachmentJS{c, c}, nil) != nil {
		t.Fatal("pooled slice or multiple attachments")
	}
	cs[0] = c
	cs[0].ResolveTarget = newJSObject()
	d.StencilLoadOp = "clear"
	if p.slot(cs, nil) != nil || p.slot(nil, &d) != nil {
		t.Fatal("pooled resolve or stencil")
	}
	d.StencilLoadOp = ""
	d.DepthReadOnly = true
	if p.slot(nil, &d) != nil {
		t.Fatal("pooled read-only depth")
	}
}

func BenchmarkBrowserPass(b *testing.B) {
	ref := newJSObject()
	// Object returns its argument synchronously, avoiding a Go callback
	// transition that real WebGPU encoders don't need.
	ref.Set("beginRenderPass", objectCtor)
	d := &Device{}
	c := []RenderPassColorAttachmentJS{{View: newJSObject(), LoadOp: "clear", StoreOp: "store", ClearA: 1}}
	z := &RenderPassDepthStencilAttachmentJS{View: newJSObject(), DepthLoadOp: "clear", DepthStoreOp: "store", DepthClearValue: 1}
	for _, tc := range []struct {
		name string
		e    *CommandEncoder
	}{{"fresh", NewCommandEncoder(ref)}, {"reuse", d.WrapCommandEncoder(ref)}} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				tc.e.BeginPass("scene", c, z)
			}
		})
	}
}
