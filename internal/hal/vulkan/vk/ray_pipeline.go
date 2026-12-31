//go:build !(js && wasm)

package vk

import "unsafe"

func (c *Commands) HasRayPipeline() bool {
	return c.createRayTracingPipelinesKHR != nil && c.getRayTracingShaderGroupHandlesKHR != nil && c.cmdTraceRaysKHR != nil
}

// CreateRayPipeline creates a single pipeline without a deferred operation
// or a driver pipeline cache. The caller owns the returned handle.
func (c *Commands) CreateRayPipeline(d Device, info *RayTracingPipelineCreateInfoKHR, out *Pipeline) Result {
	if !c.HasRayPipeline() {
		return ErrorExtensionNotPresent
	}
	var zero uint64
	var allocator unsafe.Pointer
	count := uint32(1)
	result := ErrorInitializationFailed
	err := ffiCall(&sigCreateRayPipeline, c.createRayTracingPipelinesKHR, unsafe.Pointer(&result), []unsafe.Pointer{
		unsafe.Pointer(&d), unsafe.Pointer(&zero), unsafe.Pointer(&zero), unsafe.Pointer(&count), unsafe.Pointer(&info), unsafe.Pointer(&allocator), unsafe.Pointer(&out)})
	if err != nil {
		return ErrorInitializationFailed
	}
	return result
}

func (c *Commands) RayGroupHandles(d Device, p Pipeline, count uint32, out []byte) Result {
	if !c.HasRayPipeline() {
		return ErrorExtensionNotPresent
	}
	first, size, data := uint32(0), uint64(len(out)), unsafe.SliceData(out)
	result := ErrorInitializationFailed
	err := ffiCall(&sigRayHandles, c.getRayTracingShaderGroupHandlesKHR, unsafe.Pointer(&result), []unsafe.Pointer{
		unsafe.Pointer(&d), unsafe.Pointer(&p), unsafe.Pointer(&first), unsafe.Pointer(&count), unsafe.Pointer(&size), unsafe.Pointer(&data)})
	if err != nil {
		return ErrorInitializationFailed
	}
	return result
}

// CmdTraceRaysKHR records ray generation, miss, hit and callable tables.
// Check HasRayPipeline before recording.
func (c *Commands) CmdTraceRaysKHR(cmd CommandBuffer, tables *[4]StridedDeviceAddressRegionKHR, w, h, z uint32) error {
	gen, miss, hit, callable := &tables[0], &tables[1], &tables[2], &tables[3]
	return ffiCall(&sigTraceRays, c.cmdTraceRaysKHR, nil, []unsafe.Pointer{unsafe.Pointer(&cmd), unsafe.Pointer(&gen), unsafe.Pointer(&miss), unsafe.Pointer(&hit), unsafe.Pointer(&callable), unsafe.Pointer(&w), unsafe.Pointer(&h), unsafe.Pointer(&z)})
}
