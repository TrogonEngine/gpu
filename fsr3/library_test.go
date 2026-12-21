package fsr3

import (
	"errors"
	"runtime"
	"testing"
	"unsafe"
)

func TestFrameLayout(t *testing.T) {
	var f Frame
	if unsafe.Sizeof(f) != 184 || unsafe.Offsetof(f.Index) != 72 || unsafe.Offsetof(f.Eye) != 136 {
		t.Fatal("native frame layout changed")
	}
}

func TestRejectRelativeProvider(t *testing.T) {
	lib, err := Open("relative.so")
	if err == nil || lib != nil {
		t.Fatal("relative provider accepted")
	}
	if (runtime.GOOS != "linux" || runtime.GOARCH != "amd64") && !errors.Is(err, errors.ErrUnsupported) {
		t.Fatal(err)
	}
}
