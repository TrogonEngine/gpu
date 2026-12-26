// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"runtime"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/metal/mslmap"
)

// AccelerationStructure implements hal.AccelerationStructure for Metal.
//
// Wraps an id<MTLAccelerationStructure> created via
// [MTLDevice newAccelerationStructureWithSize:].
//
// Reference: Rust wgpu-hal metal/mod.rs:1397 (AccelerationStructure { raw }).
type AccelerationStructure struct {
	raw    ID // id<MTLAccelerationStructure>
	device *Device
	// parts are the bottom-level structures the instances of a top-level one
	// refer to. The records name them by resource ID, which Metal does not
	// follow: every encoder that traces the scene has to declare them.
	parts []ID
}

var _ hal.AccelerationStructure = (*AccelerationStructure)(nil)

// Destroy releases the acceleration structure.
func (as *AccelerationStructure) Destroy() {
	if as == nil || as.raw == 0 {
		return
	}
	if as.device != nil {
		as.device.scenes.Delete(uintptr(as.raw))
	}
	Release(as.raw)
	as.raw, as.parts, as.device = 0, nil, nil
}

// NativeHandle returns the raw MTLAccelerationStructure handle.
func (as *AccelerationStructure) NativeHandle() uintptr {
	if as == nil {
		return 0
	}
	return uintptr(as.raw)
}

// --------------------------------------------------------------------------
// MTLAccelerationStructureUsage constants
// --------------------------------------------------------------------------

// MTLAccelerationStructureUsage describes how the AS will be used.
type MTLAccelerationStructureUsage NSUInteger

const (
	MTLAccelerationStructureUsageNone            MTLAccelerationStructureUsage = 0
	MTLAccelerationStructureUsageRefit           MTLAccelerationStructureUsage = 1 << 0
	MTLAccelerationStructureUsagePreferFastBuild MTLAccelerationStructureUsage = 1 << 1
	MTLAccelerationStructureUsageExtendedLimits  MTLAccelerationStructureUsage = 1 << 2
)

// MTLAccelerationStructureInstanceDescriptorType identifies instance layout.
type MTLAccelerationStructureInstanceDescriptorType NSUInteger

const (
	MTLAccelerationStructureInstanceDescriptorTypeDefault  MTLAccelerationStructureInstanceDescriptorType = 0
	MTLAccelerationStructureInstanceDescriptorTypeUserID   MTLAccelerationStructureInstanceDescriptorType = 1
	MTLAccelerationStructureInstanceDescriptorTypeMotion   MTLAccelerationStructureInstanceDescriptorType = 2
	MTLAccelerationStructureInstanceDescriptorTypeIndirect MTLAccelerationStructureInstanceDescriptorType = 3
)

// --------------------------------------------------------------------------
// Build sizes query
// --------------------------------------------------------------------------

// getAccelerationStructureBuildSizes queries Metal for the acceleration structure
// sizes needed to build from the given descriptor.
//
// Creates a transient MTLAccelerationStructureDescriptor, calls
// [MTLDevice accelerationStructureSizesWithDescriptor:], and returns the
// three sizes. The descriptor is released after the query.
//
// Reference: Rust wgpu-hal metal/device.rs:2076-2091.
func (d *Device) getAccelerationStructureBuildSizes(desc *hal.GetAccelerationStructureBuildSizesDescriptor) hal.AccelerationStructureBuildSizes {
	if desc == nil || desc.Entries == nil {
		return hal.AccelerationStructureBuildSizes{}
	}

	pool := NewAutoreleasePool()
	defer pool.Drain()

	mtlDesc := mapAccelerationStructureDescriptor(desc.Entries, desc.Flags)
	if mtlDesc == 0 {
		return hal.AccelerationStructureBuildSizes{}
	}
	defer Release(mtlDesc)

	// MTLAccelerationStructureSizes accelerationStructureSizesWithDescriptor:
	// Returns a struct { NSUInteger accelerationStructureSize;
	//                     NSUInteger buildScratchBufferSize;
	//                     NSUInteger refitScratchBufferSize; }
	// which is 3 x uint (24 bytes on 64-bit).
	var sizes [3]uint64
	_ = msgSend(d.raw, Sel("accelerationStructureSizesWithDescriptor:"),
		mtlASSizesType, unsafe.Pointer(&sizes),
		argPointer(uintptr(mtlDesc)),
	)

	return hal.AccelerationStructureBuildSizes{
		AccelerationStructureSize: sizes[0],
		BuildScratchSize:          sizes[1],
		UpdateScratchSize:         sizes[2],
	}
}

// mtlASSizesType describes MTLAccelerationStructureSizes =
// { NSUInteger, NSUInteger, NSUInteger }.
var mtlASSizesType = mtlSizeType // same layout: 3 x uint64

// --------------------------------------------------------------------------
// Acceleration structure descriptor mapping
// --------------------------------------------------------------------------

// mapAccelerationStructureDescriptor converts HAL entries + flags into a
// transient Metal descriptor suitable for size queries and builds.
//
// The caller owns the returned ID and must Release it.
//
// Reference: Rust wgpu-hal metal/conv.rs:379-494.
func mapAccelerationStructureDescriptor(entries *hal.AccelerationStructureEntries, flags gputypes.AccelerationStructureFlags) ID {
	var mtlDesc ID

	switch {
	case entries.Instances != nil:
		mtlDesc = mapInstanceDescriptor(entries.Instances)
	case len(entries.Triangles) > 0:
		mtlDesc = mapTrianglesDescriptor(entries.Triangles)
	case len(entries.AABBs) > 0:
		mtlDesc = mapAABBsDescriptor(entries.AABBs)
	default:
		return 0
	}

	if mtlDesc == 0 {
		return 0
	}

	// Map build flags → MTLAccelerationStructureUsage.
	var usage MTLAccelerationStructureUsage
	if flags&gputypes.ASFlagAllowUpdate != 0 {
		usage |= MTLAccelerationStructureUsageRefit
	}
	if flags&gputypes.ASFlagPreferFastBuild != 0 {
		usage |= MTLAccelerationStructureUsagePreferFastBuild
	}
	_ = MsgSend(mtlDesc, Sel("setUsage:"), uintptr(usage))

	return mtlDesc
}

// mapInstanceDescriptor creates an MTLInstanceAccelerationStructureDescriptor.
func mapInstanceDescriptor(instances *hal.AccelerationStructureInstances) ID {
	cls := GetClass("MTLInstanceAccelerationStructureDescriptor")
	if cls == 0 {
		return 0
	}
	desc := MsgSend(ID(cls), Sel("descriptor"))
	if desc == 0 {
		return 0
	}
	Retain(desc)

	// The records of tlasInstanceToBytes. The type sets their stride too.
	_ = MsgSend(desc, Sel("setInstanceDescriptorType:"),
		uintptr(MTLAccelerationStructureInstanceDescriptorTypeIndirect))
	_ = MsgSend(desc, Sel("setInstanceCount:"), uintptr(instances.Count))

	if instances.Buffer != nil {
		buf, ok := instances.Buffer.(*Buffer)
		if ok && buf != nil {
			_ = MsgSend(desc, Sel("setInstanceDescriptorBuffer:"), uintptr(buf.raw))
			_ = MsgSend(desc, Sel("setInstanceDescriptorBufferOffset:"), uintptr(instances.Offset))
		}
	}

	return desc
}

// mapTrianglesDescriptor creates an MTLPrimitiveAccelerationStructureDescriptor
// for triangle geometry.
func mapTrianglesDescriptor(triangles []hal.AccelerationStructureTriangles) ID {
	// Build NSMutableArray of geometry descriptors.
	arrCls := GetClass("NSMutableArray")
	if arrCls == 0 {
		return 0
	}
	arr := MsgSend(MsgSend(ID(arrCls), Sel("alloc")), Sel("initWithCapacity:"), uintptr(len(triangles)))
	if arr == 0 {
		return 0
	}
	defer Release(arr)

	for _, tri := range triangles {
		geomCls := GetClass("MTLAccelerationStructureTriangleGeometryDescriptor")
		if geomCls == 0 {
			return 0
		}
		geomDesc := MsgSend(ID(geomCls), Sel("descriptor"))
		if geomDesc == 0 {
			return 0
		}

		// Vertex buffer
		if tri.VertexBuffer != nil {
			if buf, ok := tri.VertexBuffer.(*Buffer); ok && buf != nil {
				_ = MsgSend(geomDesc, Sel("setVertexBuffer:"), uintptr(buf.raw))
				vertexOffset := uint64(tri.FirstVertex) * tri.VertexStride
				_ = MsgSend(geomDesc, Sel("setVertexBufferOffset:"), uintptr(vertexOffset))
			}
		}
		_ = MsgSend(geomDesc, Sel("setVertexStride:"), uintptr(tri.VertexStride))
		// MTLAttributeFormat has the values of MTLVertexFormat.
		_ = MsgSend(geomDesc, Sel("setVertexFormat:"), uintptr(vertexFormatToMTL(tri.VertexFormat)))

		// Index buffer
		if tri.Indices != nil {
			if buf, ok := tri.Indices.Buffer.(*Buffer); ok && buf != nil {
				_ = MsgSend(geomDesc, Sel("setIndexBuffer:"), uintptr(buf.raw))
				_ = MsgSend(geomDesc, Sel("setIndexBufferOffset:"), uintptr(tri.Indices.Offset))
				_ = MsgSend(geomDesc, Sel("setIndexType:"), uintptr(indexFormatToMTL(tri.Indices.Format)))
				_ = MsgSend(geomDesc, Sel("setTriangleCount:"), uintptr(tri.Indices.Count/3))
			}
		} else {
			_ = MsgSend(geomDesc, Sel("setTriangleCount:"), uintptr(tri.VertexCount/3))
		}

		// Transform buffer
		if tri.Transform != nil {
			if buf, ok := tri.Transform.Buffer.(*Buffer); ok && buf != nil {
				_ = MsgSend(geomDesc, Sel("setTransformationMatrixBuffer:"), uintptr(buf.raw))
				_ = MsgSend(geomDesc, Sel("setTransformationMatrixBufferOffset:"), uintptr(tri.Transform.Offset))
			}
		}

		// Geometry flags
		if tri.Flags.Contains(gputypes.ASGeometryFlagOpaque) {
			msgSendVoid(geomDesc, Sel("setOpaque:"), argBool(true))
		}
		if !tri.Flags.Contains(gputypes.ASGeometryFlagNoDuplicateAnyHitInvocation) {
			_ = MsgSend(geomDesc, Sel("setAllowDuplicateIntersectionFunctionInvocation:"), uintptr(1))
		}

		_ = MsgSend(arr, Sel("addObject:"), uintptr(geomDesc))
	}

	// Create primitive descriptor with geometry array.
	primCls := GetClass("MTLPrimitiveAccelerationStructureDescriptor")
	if primCls == 0 {
		return 0
	}
	primDesc := MsgSend(ID(primCls), Sel("descriptor"))
	if primDesc == 0 {
		return 0
	}
	Retain(primDesc)
	_ = MsgSend(primDesc, Sel("setGeometryDescriptors:"), uintptr(arr))

	return primDesc
}

// mapAABBsDescriptor creates an MTLPrimitiveAccelerationStructureDescriptor
// for AABB geometry.
func mapAABBsDescriptor(aabbs []hal.AccelerationStructureAABBs) ID {
	arrCls := GetClass("NSMutableArray")
	if arrCls == 0 {
		return 0
	}
	arr := MsgSend(MsgSend(ID(arrCls), Sel("alloc")), Sel("initWithCapacity:"), uintptr(len(aabbs)))
	if arr == 0 {
		return 0
	}
	defer Release(arr)

	for _, aabb := range aabbs {
		geomCls := GetClass("MTLAccelerationStructureBoundingBoxGeometryDescriptor")
		if geomCls == 0 {
			return 0
		}
		geomDesc := MsgSend(ID(geomCls), Sel("descriptor"))
		if geomDesc == 0 {
			return 0
		}

		if aabb.Buffer != nil {
			if buf, ok := aabb.Buffer.(*Buffer); ok && buf != nil {
				_ = MsgSend(geomDesc, Sel("setBoundingBoxBuffer:"), uintptr(buf.raw))
				_ = MsgSend(geomDesc, Sel("setBoundingBoxBufferOffset:"), uintptr(aabb.Offset))
			}
		}
		_ = MsgSend(geomDesc, Sel("setBoundingBoxCount:"), uintptr(aabb.Count))
		_ = MsgSend(geomDesc, Sel("setBoundingBoxStride:"), uintptr(aabb.Stride))

		if aabb.Flags.Contains(gputypes.ASGeometryFlagOpaque) {
			msgSendVoid(geomDesc, Sel("setOpaque:"), argBool(true))
		}
		if !aabb.Flags.Contains(gputypes.ASGeometryFlagNoDuplicateAnyHitInvocation) {
			_ = MsgSend(geomDesc, Sel("setAllowDuplicateIntersectionFunctionInvocation:"), uintptr(1))
		}

		_ = MsgSend(arr, Sel("addObject:"), uintptr(geomDesc))
	}

	primCls := GetClass("MTLPrimitiveAccelerationStructureDescriptor")
	if primCls == 0 {
		return 0
	}
	primDesc := MsgSend(ID(primCls), Sel("descriptor"))
	if primDesc == 0 {
		return 0
	}
	Retain(primDesc)
	_ = MsgSend(primDesc, Sel("setGeometryDescriptors:"), uintptr(arr))

	return primDesc
}

// --------------------------------------------------------------------------
// Scenes in bind groups
// --------------------------------------------------------------------------

const (
	mtlResourceUsageRead    = 1 << 0 // MTLResourceUsageRead
	mtlRenderStageVertex    = 1 << 0 // MTLRenderStageVertex
	mtlRenderStageFragment  = 1 << 1 // MTLRenderStageFragment
	setComputeSceneSelector = "setAccelerationStructure:atBufferIndex:"
)

// setParts records the bottom-level structures of a scene and makes the scene
// known to the device: a bind group gets it as a bare handle.
func (as *AccelerationStructure) setParts(structures []hal.AccelerationStructure) {
	as.parts = make([]ID, 0, len(structures))
	for _, s := range structures {
		if part, ok := s.(*AccelerationStructure); ok && part != nil && part.raw != 0 {
			as.parts = append(as.parts, part.raw)
		}
	}
	if as.device != nil {
		as.device.scenes.Store(uintptr(as.raw), as)
	}
}

// sceneOf returns the scene behind the handle of a bind group entry.
func (d *Device) sceneOf(handle uintptr) *AccelerationStructure {
	if v, ok := d.scenes.Load(handle); ok {
		return v.(*AccelerationStructure) //nolint:forcetypeassert // setParts stores nothing else
	}
	return nil
}

// useParts declares the bottom-level structures of a scene to an encoder,
// which makes them resident and orders the work after their builds. Rust
// wgpu-hal adds them to a residency set of the command buffer, which leaves
// that order to the caller. selector is a form of useResources, with the
// render stages last where it takes them.
func useParts(encoder ID, parts []ID, selector string, stages ...uintptr) {
	if encoder == 0 || len(parts) == 0 {
		return
	}
	// The array travels as a uintptr, which keeps nothing in place.
	var pinner runtime.Pinner
	pinner.Pin(&parts[0])
	defer pinner.Unpin()
	args := append([]uintptr{uintptr(unsafe.Pointer(&parts[0])), uintptr(len(parts)), mtlResourceUsageRead}, stages...)
	_ = MsgSend(encoder, Sel(selector), args...)
}

// deviceSupportsRayQuery reports whether shaders of every stage can trace
// rays inline: the Apple6 family, and the Macs that say so for both compute
// and render stages (Rust wgpu-hal metal/adapter.rs supports_raytracing).
func deviceSupportsRayQuery(device ID) bool {
	platform := mslmap.PlatformMacOS
	if runtime.GOOS == "ios" {
		platform = mslmap.PlatformIOS
	}
	if !rayQuerySystem(platform, operatingSystemVersion()) {
		return false
	}
	if DeviceSupportsFamily(device, MTLGPUFamilyApple6) {
		return true
	}
	for _, name := range []string{"supportsRaytracing", "supportsRaytracingFromRender"} {
		if sel := Sel(name); !respondsTo(device, sel) || !MsgSendBool(device, sel) {
			return false
		}
	}
	return true
}

// --------------------------------------------------------------------------
// Command encoder: build, copy, barrier, compact-size
// --------------------------------------------------------------------------

// enterAccelerationStructureEncoder creates or returns the active
// MTLAccelerationStructureCommandEncoder for the current command buffer.
//
// Metal command buffers support one active encoder at a time. This method
// ends any existing blit encoder before creating the AS encoder, matching
// the Rust pattern in enter_acceleration_structure_builder.
//
// Reference: Rust wgpu-hal metal/command.rs:264-281.
func (e *CommandEncoder) enterAccelerationStructureEncoder() ID {
	if e.cmdBuffer == 0 {
		return 0
	}

	pool := NewAutoreleasePool()
	defer pool.Drain()

	encoder := MsgSend(e.cmdBuffer, Sel("accelerationStructureCommandEncoder"))
	if encoder == 0 {
		return 0
	}
	Retain(encoder)
	return encoder
}

// buildAccelerationStructures builds one or more acceleration structures.
//
// Creates a transient MTLAccelerationStructureCommandEncoder and issues either
// buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset: (full build)
// or refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:
// (incremental update) for each descriptor.
//
// The encoder is ended and released after all builds complete.
//
// Reference: Rust wgpu-hal metal/command.rs:1840-1879.
func (e *CommandEncoder) buildAccelerationStructures(descriptors []hal.BuildAccelerationStructureDescriptor) {
	if len(descriptors) == 0 {
		return
	}

	encoder := e.enterAccelerationStructureEncoder()
	if encoder == 0 {
		return
	}
	defer func() {
		_ = MsgSend(encoder, Sel("endEncoding"))
		Release(encoder)
	}()

	pool := NewAutoreleasePool()
	defer pool.Drain()

	for i := range descriptors {
		desc := &descriptors[i]
		if desc.Entries == nil || desc.DestinationAccelerationStructure == nil {
			continue
		}

		dstAS, ok := desc.DestinationAccelerationStructure.(*AccelerationStructure)
		if !ok || dstAS == nil || dstAS.raw == 0 {
			continue
		}

		mtlDesc := mapAccelerationStructureDescriptor(desc.Entries, desc.Flags)
		if mtlDesc == 0 {
			continue
		}

		if instances := desc.Entries.Instances; instances != nil {
			dstAS.setParts(instances.Structures)
			// A build of its own encoder: this makes it wait for the builds
			// of the parts, besides making them resident.
			useParts(encoder, dstAS.parts, "useResources:count:usage:")
		}

		var scratchBufRaw uintptr
		var scratchOffset uintptr
		if desc.ScratchBuffer != nil {
			if sb, ok := desc.ScratchBuffer.(*Buffer); ok && sb != nil {
				scratchBufRaw = uintptr(sb.raw)
				scratchOffset = uintptr(desc.ScratchBufferOffset)
			}
		}

		switch desc.Mode {
		case hal.AccelerationStructureBuildModeBuild:
			// buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:
			_ = MsgSend(encoder,
				Sel("buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:"),
				uintptr(dstAS.raw), uintptr(mtlDesc), scratchBufRaw, scratchOffset,
			)

		case hal.AccelerationStructureBuildModeUpdate:
			// refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:
			var srcRaw uintptr
			if desc.SourceAccelerationStructure != nil {
				if srcAS, ok := desc.SourceAccelerationStructure.(*AccelerationStructure); ok && srcAS != nil {
					srcRaw = uintptr(srcAS.raw)
				}
			}
			_ = MsgSend(encoder,
				Sel("refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:"),
				srcRaw, uintptr(mtlDesc), uintptr(dstAS.raw), scratchBufRaw, scratchOffset,
			)
		}

		Release(mtlDesc)
	}
}

// copyAccelerationStructure copies or compacts an acceleration structure.
//
// Creates a transient MTLAccelerationStructureCommandEncoder and calls either
// copyAccelerationStructure:toAccelerationStructure: (clone) or
// copyAndCompactAccelerationStructure:toAccelerationStructure: (compact).
//
// Reference: Rust wgpu-hal metal/command.rs:746-764.
func (e *CommandEncoder) copyAccelerationStructure(src, dst hal.AccelerationStructure, copyMode gputypes.AccelerationStructureCopyMode) {
	srcAS, ok := src.(*AccelerationStructure)
	if !ok || srcAS == nil || srcAS.raw == 0 {
		return
	}
	dstAS, ok := dst.(*AccelerationStructure)
	if !ok || dstAS == nil || dstAS.raw == 0 {
		return
	}

	encoder := e.enterAccelerationStructureEncoder()
	if encoder == 0 {
		return
	}
	defer func() {
		_ = MsgSend(encoder, Sel("endEncoding"))
		Release(encoder)
	}()

	switch copyMode {
	case gputypes.AccelerationStructureCopyModeClone:
		_ = MsgSend(encoder,
			Sel("copyAccelerationStructure:toAccelerationStructure:"),
			uintptr(srcAS.raw), uintptr(dstAS.raw),
		)
	case gputypes.AccelerationStructureCopyModeCompact:
		_ = MsgSend(encoder,
			Sel("copyAndCompactAccelerationStructure:toAccelerationStructure:"),
			uintptr(srcAS.raw), uintptr(dstAS.raw),
		)
	}
}

// readAccelerationStructureCompactSize writes the post-compaction size
// of an acceleration structure into a buffer.
//
// Creates a transient MTLAccelerationStructureCommandEncoder and calls
// writeCompactedAccelerationStructureSize:toBuffer:offset:.
//
// Reference: Rust wgpu-hal metal/command.rs:1887-1898.
func (e *CommandEncoder) readAccelerationStructureCompactSize(accelStruct hal.AccelerationStructure, buffer hal.Buffer, offset uint64) {
	asObj, ok := accelStruct.(*AccelerationStructure)
	if !ok || asObj == nil || asObj.raw == 0 {
		return
	}
	buf, ok := buffer.(*Buffer)
	if !ok || buf == nil || buf.raw == 0 {
		return
	}

	encoder := e.enterAccelerationStructureEncoder()
	if encoder == 0 {
		return
	}
	defer func() {
		_ = MsgSend(encoder, Sel("endEncoding"))
		Release(encoder)
	}()

	_ = MsgSend(encoder,
		Sel("writeCompactedAccelerationStructureSize:toBuffer:offset:"),
		uintptr(asObj.raw), uintptr(buf.raw), uintptr(offset),
	)
}
