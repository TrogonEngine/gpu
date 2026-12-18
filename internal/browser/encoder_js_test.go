package browser

import (
	"syscall/js"
	"testing"
)

func TestTransientEncoderReceivers(t *testing.T) {
	// Expose only the methods used by this command stream. Constructing
	// the wrappers must not bind every possible method on every pass.
	cmd, render, compute := newJSObject(), newJSObject(), newJSObject()
	var calls int
	method := func(obj js.Value, name string, result js.Value, args ...any) {
		fn := js.FuncOf(func(this js.Value, got []js.Value) any {
			calls++
			if !this.Equal(obj) || len(got) != len(args) {
				t.Errorf("%s: wrong receiver or argument count", name)
				return result
			}
			for i, want := range args {
				if !got[i].Equal(js.ValueOf(want)) {
					t.Errorf("%s argument %d: got %v, want %v", name, i, got[i], want)
				}
			}
			return result
		})
		t.Cleanup(fn.Release)
		obj.Set(name, fn)
	}
	desc, buffer, done := newJSObject(), newJSObject(), newJSObject()
	method(cmd, "beginRenderPass", render, desc)
	method(render, "setIndexBuffer", js.Undefined(), buffer, "uint32", 8, 16)
	method(render, "drawIndexed", js.Undefined(), 3, 1, 0, -2, 0)
	method(render, "end", js.Undefined())
	method(cmd, "beginComputePass", compute, desc)
	method(compute, "dispatchWorkgroups", js.Undefined(), 4, 5, 6)
	method(compute, "end", js.Undefined())
	method(cmd, "finish", done)
	e := NewCommandEncoder(cmd)
	r := e.BeginRenderPass(desc)
	r.SetIndexBuffer(buffer, "uint32", 8, 16)
	r.DrawIndexed(3, 1, 0, -2, 0)
	r.End()
	c := e.BeginComputePass(desc)
	c.DispatchWorkgroups(4, 5, 6)
	c.End()
	if !e.Finish(js.Undefined()).Ref().Equal(done) || calls != 8 {
		t.Fatal("command stream incomplete")
	}
}
