//go:build !(js && wasm)

package wgpu

import "errors"

// SupportsRayPipeline reports whether a dedicated triangle pipeline is
// available on this device. Request FeatureRayQuery when opening the device.
func (d *Device) SupportsRayPipeline() bool {
	return d != nil && d.impl.SupportsRayPipeline()
}

// TraceRays synchronously traces up to 1<<20 opaque closest-hit rays.
// Each input contains origin.xyz, tMin, direction.xyz, tMax. Values must be
// finite, with a nonzero direction and 0 <= tMin < tMax. Results contain
// instance CustomData, primitive index, math.Float32bits(t) and instance
// index. A miss sets both IDs and the instance index to ^uint32(0) and t to 0.
// The call waits for GPU completion. Serialize with queue activity and
// device release. Prefer a single batch for picking or offline queries.
func (d *Device) TraceRays(scene *RayScene, rays [][8]float32) ([][4]uint32, error) {
	if d == nil {
		return nil, errors.New("wgpu: nil device")
	}
	return d.impl.TraceRays(raySceneImpl(scene), rays)
}
