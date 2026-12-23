//go:build !(js && wasm)

package wgpu

import "testing"

// The recording interfaces are optional. An encoder on a backend without
// those interfaces must never call the provider or consume the recording.
func TestUnsupportedNativeStoragePass(t *testing.T) {
	f := newZeroSizeFixture(t)
	enc := f.encoder(t)
	record := func(_, _, _ uintptr, _ []uintptr) error {
		t.Fatal("called native provider on an unsupported device")
		return nil
	}
	for _, pass := range []func([]*Texture, func(uintptr, uintptr, uintptr, []uintptr) error) error{
		enc.MetalStoragePass, enc.VulkanStoragePass,
	} {
		if err := pass([]*Texture{nil}, record); err == nil {
			t.Fatal("accepted native command recording on an unsupported device")
		}
	}
	if _, err := enc.Finish(); err != nil {
		t.Fatal(err)
	}
}
