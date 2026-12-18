//go:build !linux || android || (!amd64 && !arm64) || goffi_static

package vulkan

import "github.com/gogpu/gputypes"

func keepDriverTLS(gputypes.AdapterInfo) {}
