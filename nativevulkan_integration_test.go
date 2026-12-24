//go:build integration && !(js && wasm)

package wgpu_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	gw "github.com/trogonengine/gpu"
	_ "github.com/trogonengine/gpu/internal/hal/vulkan"
)

// validationLog keeps what the Vulkan validation layer says during a test.
// The backend routes the layer's messages to the module logger with the VUID in
// the "id" attribute.
type validationLog struct {
	mu   sync.Mutex
	msgs []string
}

func (l *validationLog) Enabled(_ context.Context, level slog.Level) bool {
	return level >= slog.LevelInfo
}
func (l *validationLog) WithAttrs([]slog.Attr) slog.Handler { return l }
func (l *validationLog) WithGroup(string) slog.Handler      { return l }
func (l *validationLog) Handle(_ context.Context, r slog.Record) error {
	var id, detail string
	r.Attrs(func(a slog.Attr) bool {
		switch a.Key {
		case "id":
			id = a.Value.String()
		case "message", "msg":
			detail = a.Value.String()
		}
		return true
	})
	if r.Level < slog.LevelWarn || id == "" {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.msgs = append(l.msgs, fmt.Sprintf("%s: %s %s", id, r.Message, detail))
	return nil
}

// failOnValidation fails the test at its end for every message of the
// validation layer. Call it before the instance is created.
func failOnValidation(t testing.TB) {
	t.Helper()
	log := &validationLog{}
	previous := gw.Logger()
	gw.SetLogger(slog.New(log))
	t.Cleanup(func() {
		gw.SetLogger(previous)
		log.mu.Lock()
		defer log.mu.Unlock()
		for i, m := range log.msgs {
			if i == 5 {
				t.Errorf("and %d more validation messages", len(log.msgs)-i)
				break
			}
			t.Errorf("Vulkan validation: %s", strings.TrimSpace(m))
		}
	})
}

// openVulkan opens the strongest Vulkan device with the features and the
// validation layer, and fails the test at its end for every message of the
// layer. It skips where the device or a feature is missing; TROGON_VULKAN=1
// makes that a failure, so a machine with the card cannot pass by skipping.
func openVulkan(t testing.TB, features ...gputypes.Feature) *gw.Device {
	t.Helper()
	missing := func(format string, args ...any) {
		t.Helper()
		if os.Getenv("TROGON_VULKAN") != "" {
			t.Fatalf(format, args...)
		}
		t.Skipf(format, args...)
	}
	failOnValidation(t)
	instance, err := gw.CreateInstance(&gw.InstanceDescriptor{Backends: gw.BackendsVulkan, Flags: gputypes.InstanceFlagsDebug})
	if err != nil {
		missing("no Vulkan: %v", err)
	}
	t.Cleanup(instance.Release)
	adapter, err := instance.RequestAdapter(&gw.RequestAdapterOptions{PowerPreference: gputypes.PowerPreferenceHighPerformance})
	if err != nil {
		missing("no Vulkan adapter: %v", err)
	}
	t.Cleanup(adapter.Release)
	var want gputypes.Features
	for _, f := range features {
		if !adapter.Features().Contains(f) {
			missing("%s has no feature %#x", adapter.Info().Name, uint64(f))
		}
		want.Insert(f)
	}
	device, err := adapter.RequestDevice(&gw.DeviceDescriptor{RequiredFeatures: want, RequiredLimits: adapter.Limits()})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(device.Release)
	t.Log(adapter.Info().Name)
	return device
}

// must returns v, or stops the test. It releases v when the test ends.
func must[T interface{ Release() }](v T, err error) func(testing.TB) T {
	return func(t testing.TB) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(v.Release)
		return v
	}
}

// readTexture copies an RGBA8 texture back and returns its pixels, row by row.
func readTexture(t testing.TB, d *gw.Device, texture *gw.Texture, width, height uint32) []uint32 {
	t.Helper()
	pitch := (width*4 + 255) &^ 255
	stage := must(d.CreateBuffer(&gw.BufferDescriptor{Size: uint64(pitch * height), Usage: gw.BufferUsageMapRead | gw.BufferUsageCopyDst}))(t)
	encoder, err := d.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	encoder.CopyTextureToBuffer(texture, stage, []gw.BufferTextureCopy{{
		BufferLayout: gw.ImageDataLayout{BytesPerRow: pitch, RowsPerImage: height},
		TextureBase:  gw.ImageCopyTexture{Texture: texture},
		Size:         gw.Extent3D{Width: width, Height: height, DepthOrArrayLayers: 1},
	}})
	submit(t, d, encoder)
	raw := readBuffer(t, stage, uint64(pitch*height))
	out := make([]uint32, 0, width*height)
	for y := range height {
		for x := range width {
			out = append(out, binary.LittleEndian.Uint32(raw[y*pitch+x*4:]))
		}
	}
	return out
}

func submit(t testing.TB, d *gw.Device, encoder *gw.CommandEncoder) {
	t.Helper()
	commands, err := encoder.Finish()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Queue().Submit(commands); err != nil {
		t.Fatal(err)
	}
}

// readBuffer waits for the GPU and copies a mappable buffer.
func readBuffer(t testing.TB, stage *gw.Buffer, size uint64) []byte {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if err := stage.Map(ctx, gw.MapModeRead, 0, size); err != nil {
		t.Fatal(err)
	}
	mapped, err := stage.MappedRange(0, size)
	if err != nil {
		t.Fatal(err)
	}
	out := bytes.Clone(mapped.Bytes())
	if err := stage.Unmap(); err != nil {
		t.Fatal(err)
	}
	return out
}
