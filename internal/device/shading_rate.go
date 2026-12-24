//go:build !(js && wasm)

package device

// ShadingRateTileSize returns the pixels that a texel of a shading rate
// texture covers, or zeros on a device without them.
func (d *Device) ShadingRateTileSize() (width, height uint32) {
	d = orZero(d)
	if d.core == nil || d.released.Load() {
		return 0, 0
	}
	return d.core.ShadingRateTileSize()
}
