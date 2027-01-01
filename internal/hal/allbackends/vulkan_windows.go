//go:build amd64 || arm64

package allbackends

// The native Vulkan binding uses 64-bit dispatchable handles.
import _ "github.com/trogonengine/gpu/internal/hal/vulkan"
