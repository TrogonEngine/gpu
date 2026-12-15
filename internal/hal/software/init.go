//go:build !(js && wasm)

package software

import "github.com/trogonengine/gpu/internal/hal"

// init registers the software backend with the HAL registry.
func init() {
	hal.RegisterBackend(Backend{})
}
