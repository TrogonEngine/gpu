//go:build !(js && wasm)

package wgpu

import (
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
)

func TestReusableRenderPass(t *testing.T) {
	s := newRedundantStateScene(t)
	e, err := s.device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	desc := &RenderPassDescriptor{Label: "depth"}
	var first *RenderPassEncoder
	var calls []string
	for i := range 4 {
		p, err := e.BeginReusableRenderPass(desc)
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			first = p
		} else if first != p {
			t.Fatal("did not reuse the render handle")
		}
		s.setAll(p, 0)
		if nested, err := e.BeginReusableRenderPass(desc); err == nil || nested != nil {
			t.Fatal("allowed nested render pass")
		}
		p.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 3, InstanceCount: 1})
		if err := p.End(); err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			calls = slices.Clone(s.pass.calls)
		}
		if len(calls) != 6 || !slices.Equal(s.pass.calls, calls) {
			t.Fatalf("pass %d lost bindings or recorded extra work: %v", i, s.pass.calls)
		}
		s.pass.calls = s.pass.calls[:0]
		desc.Label = "color"
	}
	other, err := e.BeginRenderPass(desc)
	if err != nil || other == first {
		t.Fatalf("expected a separate render handle, got %v", err)
	}
	if err := other.End(); err != nil {
		t.Fatal(err)
	}
	cmd, err := e.Finish()
	if err != nil {
		t.Fatal(err)
	}
	cmd.Release()
	if _, err := e.BeginReusableRenderPass(desc); err == nil {
		t.Fatal("reopened finished encoder")
	}
}

func TestReusableComputePass(t *testing.T) {
	dev := newNoopComputeDevice(t)
	e, err := dev.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	p, err := e.BeginReusableComputePass(nil)
	if err != nil {
		t.Fatal(err)
	}
	if nested, err := e.BeginReusableComputePass(nil); err == nil || nested != nil {
		t.Fatal("allowed nested compute pass")
	}
	if err := p.End(); err != nil {
		t.Fatal(err)
	}
	other, err := e.BeginComputePass(nil)
	if err != nil || other == p {
		t.Fatalf("expected a separate compute handle, got %v", err)
	}
	if err := other.End(); err != nil {
		t.Fatal(err)
	}
	second, err := e.BeginReusableComputePass(&ComputePassDescriptor{Label: "lighting"})
	if err != nil || second != p {
		t.Fatalf("expected the borrowed compute handle, got %v", err)
	}
	if err := second.End(); err != nil {
		t.Fatal(err)
	}
	cmd, err := e.Finish()
	if err != nil {
		t.Fatal(err)
	}
	cmd.Release()
	if _, err := e.BeginReusableComputePass(nil); err == nil {
		t.Fatal("reopened finished encoder")
	}
}

// Approximate a frame with 44 render passes and 20 compute passes. No
// draws are needed to isolate the cost of beginning and ending each pass.
func BenchmarkNativePassStorage(b *testing.B) {
	for _, reuse := range []bool{false, true} {
		name := "independent"
		if reuse {
			name = "reusable"
		}
		b.Run(name, func(b *testing.B) {
			dev := newNoopComputeDevice(b)
			desc := &RenderPassDescriptor{}
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				e, err := dev.CreateCommandEncoder(nil)
				if err != nil {
					b.Fatal(err)
				}
				render, compute := e.BeginRenderPass, e.BeginComputePass
				if reuse {
					render, compute = e.BeginReusableRenderPass, e.BeginReusableComputePass
				}
				for i := range 44 {
					if i < 20 {
						c, err := compute(nil)
						if err != nil {
							b.Fatal(err)
						}
						if err := c.End(); err != nil {
							b.Fatal(err)
						}
					}
					r, err := render(desc)
					if err != nil {
						b.Fatal(err)
					}
					if err := r.End(); err != nil {
						b.Fatal(err)
					}
				}
				cmd, err := e.Finish()
				if err != nil {
					b.Fatal(err)
				}
				cmd.Release()
			}
		})
	}
}
