//go:build linux && !android && (amd64 || arm64) && !goffi_static

package vulkan

import (
	"testing"

	"github.com/gogpu/gputypes"
)

func TestDriverTLSName(t *testing.T) {
	good := gputypes.AdapterInfo{Backend: gputypes.BackendVulkan, VendorID: 0x10de, Driver: "NVIDIA", DriverInfo: "620.85.02"}
	if got := tlsName(good); got != "libnvidia-tls.so.620.85.02" {
		t.Fatal(got)
	}
	for _, s := range []string{"", "620", "620.", "..2", "620.85.02/other", "620.85.02\x00", "620.85-dev", "123456.1", "620.85.02.1.5"} {
		info := good
		info.DriverInfo = s
		if got := tlsName(info); got != "" {
			t.Errorf("%q -> %q", s, got)
		}
	}
	mesa, other, wrongAPI := good, good, good
	mesa.Driver = "NVK"
	other.VendorID = 0
	wrongAPI.Backend = gputypes.BackendMetal
	for _, info := range []gputypes.AdapterInfo{mesa, other, wrongAPI} {
		if got := tlsName(info); got != "" {
			t.Errorf("%+v -> %q", info, got)
		}
	}
}
