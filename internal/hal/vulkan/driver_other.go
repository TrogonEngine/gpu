//go:build !linux || android || (!amd64 && !arm64)

package vulkan

import "github.com/gogpu/gputypes"

func keepDriverTLS(gputypes.AdapterInfo) {}
