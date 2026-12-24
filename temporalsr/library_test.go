package temporalsr

import (
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/trogonengine/gpu/fsr3"
)

func TestFrameABI(t *testing.T) {
	var f fsr3.Frame
	if unsafe.Sizeof(f) != 184 || unsafe.Offsetof(f.Images) != 32 || unsafe.Offsetof(f.Width) != 88 ||
		unsafe.Offsetof(f.JitterX) != 112 || unsafe.Offsetof(f.Eye) != 136 {
		t.Fatal("frame no longer matches tools/temporalsr/frame.h")
	}
}

func TestFrameGenerationABI(t *testing.T) {
	var f FrameGeneration
	if unsafe.Sizeof(f) != 440 || unsafe.Offsetof(f.Images) != 32 || unsafe.Offsetof(f.Width) != 80 ||
		unsafe.Offsetof(f.JitterX) != 112 || unsafe.Offsetof(f.ViewToClip) != 136 || unsafe.Offsetof(f.Eye) != 392 {
		t.Fatal("the call no longer matches struct Generation of the bridges", unsafe.Sizeof(f), unsafe.Offsetof(f.ViewToClip), unsafe.Offsetof(f.Eye))
	}
}

func TestInvalidBridge(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing")
	for _, tc := range []struct {
		path, provider string
		instance       uintptr
	}{
		{"relative", "xess", 1}, {missing, "dlss", 0}, {missing, "unknown", 1}, {missing, "metalfx", 0},
	} {
		if lib, err := Open(tc.path, tc.provider, tc.instance); err == nil || lib != nil {
			t.Fatal("accepted", tc)
		}
	}
	if release, err := PrepareXeSS(missing); err == nil || release != nil {
		t.Fatal("registered missing provider")
	}
	if release, err := PrepareDLSSG(missing); err == nil || release != nil {
		t.Fatal("registered missing frame generation")
	}
	path, unlock, err := VulkanRequirements(nil, 0, 0)
	defer unlock()
	if path != "" || err != nil {
		t.Fatal("failed initialization changed default device creation", path, err)
	}
}

func TestUnopenedLibrary(t *testing.T) {
	for _, lib := range []*Library{nil, {}} {
		if err := lib.Call(&fsr3.Frame{}); err == nil {
			t.Error("unopened provider accepted a frame")
		}
		if err := lib.Generate(&FrameGeneration{}); err == nil {
			t.Error("unopened provider generated a frame")
		}
		if err := lib.Close(); err != nil {
			t.Errorf("close unopened provider: %v", err)
		}
	}
}
