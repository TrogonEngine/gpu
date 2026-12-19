//go:build !rust && !(js && wasm)

package resource

import (
	"context"
	"errors"
	"testing"

	"github.com/trogonengine/gpu/internal/core"
)

func TestBufferWaitAfterCancellation(t *testing.T) {
	w := new(core.Buffer).Waiter()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	p := acquireMapPending(nil, w)
	defer p.Release()
	if err := p.Wait(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled wait = %v", err)
	}
	w.Signal(&core.BufferMapError{Kind: core.BufferMapErrKindDestroyed})
	if err := p.Wait(context.Background()); !errors.Is(err, ErrBufferDestroyed) {
		t.Fatalf("retry = %v", err)
	}
	if ready, err := p.Status(); !ready || !errors.Is(err, ErrBufferDestroyed) {
		t.Fatalf("cached status = %v, %v", ready, err)
	}
}

func TestBufferWaitCancelRelease(t *testing.T) {
	for range 64 {
		w := new(core.Buffer).Waiter()
		p := acquireMapPending(nil, w)
		ctx, cancel := context.WithCancel(context.Background())
		go cancel()
		err := p.Wait(ctx)
		p.Release()
		w.Signal(nil)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled wait = %v", err)
		}
	}
}

// One persistent worker stands in for completion notifications from Poll.
func BenchmarkBufferBackgroundWait(b *testing.B) {
	w := new(core.Buffer).Waiter()
	p := acquireMapPending(nil, w)
	defer p.Release()
	start := make(chan struct{}, 1)
	defer close(start)
	go func() {
		for range start {
			w.Signal(nil)
		}
	}()
	b.ReportAllocs()
	for b.Loop() {
		w.Reset()
		p.resolved = false
		start <- struct{}{}
		if err := p.Wait(context.Background()); err != nil {
			b.Fatal(err)
		}
	}
}
