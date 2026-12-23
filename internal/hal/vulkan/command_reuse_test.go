//go:build !(js && wasm)

package vulkan

import (
	"sync"
	"testing"

	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// Encoders waiting for GPU completion do not need the CPU scratch list.
// Discard is also a safe handoff point and works without a driver.
func TestCommandListHandoff(t *testing.T) {
	d := &Device{cmds: &vk.Commands{}}
	a := &CommandEncoder{device: d, poolManaged: true}
	b := &CommandEncoder{device: d, poolManaged: true}
	first := a.rec()
	first.SetHold(true)
	first.Draw(1, 3, 1, 0, 0)
	other := b.rec()
	if other == first || !first.Pending() {
		t.Fatal("concurrent recordings shared a list")
	}
	a.DiscardEncoding()
	next := &CommandEncoder{device: d, poolManaged: true}
	if list := next.rec(); list != first || list.Pending() || list.Holding() {
		t.Fatal("discard did not return an empty list")
	}
	if b.rec() != other || a.rec() == first {
		t.Fatal("list still owned after handoff")
	}
	next.DiscardEncoding()
	b.DiscardEncoding()
	if b.rec() != other {
		t.Fatal("lost private scratch while device slot was occupied")
	}
}

func TestConcurrentCommandLists(t *testing.T) {
	d := &Device{cmds: &vk.Commands{}}
	var group sync.WaitGroup
	for range 8 {
		group.Go(func() {
			e := &CommandEncoder{device: d, poolManaged: true}
			for range 100 {
				l := e.rec()
				if l.Holding() || l.Pending() {
					t.Error("unexpected commands from another recording")
					return
				}
				l.SetHold(true)
				l.Draw(1, 3, 1, 0, 0)
				e.DiscardEncoding()
			}
		})
	}
	group.Wait()
}
