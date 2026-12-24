// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/dx12/d3d12"
)

// Limits of acceleration structures that D3D12 fixes for every device (DirectX
// Raytracing specification, "Acceleration structure limits").
const (
	maxBlasGeometries = 1 << 24
	maxBlasPrimitives = 1 << 29
	maxTlasInstances  = 1 << 24

	// D3D12 has no limit of its own on the scenes a stage reads: they share
	// the shader resource views, of which even binding tier 1 has 128.
	maxScenesPerStage = 16

	// rayInstanceSize is the size of D3D12_RAYTRACING_INSTANCE_DESC.
	rayInstanceSize = 64
	// scratchAlignment is
	// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT.
	scratchAlignment = 256
)

// queryRaytracingTier reads D3D12_FEATURE_DATA_D3D12_OPTIONS5. It is zero on
// a runtime older than Windows 10 1809, which does not know the query.
func (a *Adapter) queryRaytracingTier(device *d3d12.ID3D12Device) {
	var options d3d12.D3D12_FEATURE_DATA_D3D12_OPTIONS5
	if device.CheckFeatureSupport(
		d3d12.D3D12_FEATURE_D3D12_OPTIONS5,
		unsafe.Pointer(&options),
		uint32(unsafe.Sizeof(options)),
	) == nil {
		a.capabilities.RaytracingTier = options.RaytracingTier
	}
}

// supportsRayQuery reports whether shaders can trace rays inline: tier 1.1
// has the RayQuery object, and shader model 6.5 its operations.
func (c *AdapterCapabilities) supportsRayQuery() bool {
	return c.RaytracingTier >= d3d12.D3D12_RAYTRACING_TIER_1_1 && c.ShaderModel >= d3d12.D3D_SHADER_MODEL_6_5
}

// applyRayQueryLimits fills the limits and alignments of ray queries on an
// adapter that has them.
func (c *AdapterCapabilities) applyRayQueryLimits(caps *hal.Capabilities) {
	if !c.supportsRayQuery() {
		return
	}
	l := &caps.Limits
	l.MaxBlasGeometryCount = maxBlasGeometries
	l.MaxBlasPrimitiveCount = maxBlasPrimitives
	l.MaxTlasInstanceCount = maxTlasInstances
	l.MaxAccelerationStructuresPerShaderStage = maxScenesPerStage
	l.MaxBuffersAndAccelerationStructuresPerShaderStage = math.MaxUint32
	caps.AlignmentsMask.RawTlasInstanceSize = rayInstanceSize
	caps.AlignmentsMask.RayTracingScratchBufferAlignment = scratchAlignment
}

// hasScene reports whether a pipeline layout binds an acceleration structure.
//
// Such a pipeline compiles every stage to DXIL whatever the device uses for
// the others: FXC stops at shader model 5.1, which has no ray queries, and
// D3D12 refuses a pipeline that mixes DXBC and DXIL stages.
func hasScene(layouts []*BindGroupLayout) bool {
	for _, l := range layouts {
		for i := range l.entries {
			if l.entries[i].Type == BindingTypeAccelerationStructure {
				return true
			}
		}
	}
	return false
}

// sceneAddress resolves the acceleration structure of a bind group entry. Its
// handle is the ID3D12Resource, which is C memory (see resourceHandles).
func sceneAddress(binding uint32, entry gputypes.BindGroupEntry) (uint64, error) {
	res, ok := entry.Resource.(gputypes.AccelerationStructureBinding)
	if !ok || res.AccelerationStructure == 0 {
		return 0, fmt.Errorf("dx12: binding %d: layout expects an acceleration structure, got %T", binding, entry.Resource)
	}
	raw := *(**d3d12.ID3D12Resource)(unsafe.Pointer(&res.AccelerationStructure))
	return raw.GetGPUVirtualAddress(), nil
}

// writeSceneDescriptor writes the view of an acceleration structure. It has an
// address in place of a resource, which must be nil.
func (d *Device) writeSceneDescriptor(address uint64, dest d3d12.D3D12_CPU_DESCRIPTOR_HANDLE) {
	desc := d3d12.D3D12_SHADER_RESOURCE_VIEW_DESC{
		Format:                  d3d12.DXGI_FORMAT_UNKNOWN,
		Shader4ComponentMapping: d3d12.D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
	}
	desc.SetRaytracingAccelerationStructure(address)
	d.raw.CreateShaderResourceView(nil, &desc, dest)
}

// transitionBuildInputs moves the buffers of acceleration structure builds to
// the states D3D12 asks for: NON_PIXEL_SHADER_RESOURCE for the vertices,
// indices, transforms, boxes and instances, UNORDERED_ACCESS for the scratch.
func (e *CommandEncoder) transitionBuildInputs(descriptors []hal.BuildAccelerationStructureDescriptor) {
	var plans []stateBarrierPlan
	plan := func(b *Buffer, before, after d3d12.D3D12_RESOURCE_STATES, needed bool) {
		if needed {
			plans = append(plans, stateBarrierPlan{
				resource: b, subresource: d3d12.D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before: before, after: after,
			})
		}
	}
	read := func(buffer hal.Buffer) {
		if b, ok := buffer.(*Buffer); ok && b != nil && b.raw != nil {
			before, after, needed := e.stateTracker.transitionBufferRead(b, d3d12.D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
			plan(b, before, after, needed)
		}
	}
	for i := range descriptors {
		if entries := descriptors[i].Entries; entries != nil {
			if entries.Instances != nil {
				read(entries.Instances.Buffer)
			}
			for j := range entries.Triangles {
				t := &entries.Triangles[j]
				read(t.VertexBuffer)
				if t.Indices != nil {
					read(t.Indices.Buffer)
				}
				if t.Transform != nil {
					read(t.Transform.Buffer)
				}
			}
			for j := range entries.AABBs {
				read(entries.AABBs[j].Buffer)
			}
		}
		if b, ok := descriptors[i].ScratchBuffer.(*Buffer); ok && b != nil && b.raw != nil {
			const scratch = d3d12.D3D12_RESOURCE_STATE_UNORDERED_ACCESS
			before, needed := e.stateTracker.transitionBuffer(b, scratch)
			plan(b, before, scratch, needed)
		}
	}
	e.emitStateBarrierPlans(plans)
}

// SubmitOffscreen submits work that no swapchain image waits for. D3D12
// presents through DXGI and has no semaphores to keep apart.
func (q *Queue) SubmitOffscreen(commandBuffers []hal.CommandBuffer) (uint64, error) {
	return q.Submit(commandBuffers)
}

// WriteFreshBuffer writes to a mappable buffer that no submission has used.
func (q *Queue) WriteFreshBuffer(buffer hal.Buffer, offset uint64, data []byte) error {
	return q.WriteBuffer(buffer, offset, data)
}
