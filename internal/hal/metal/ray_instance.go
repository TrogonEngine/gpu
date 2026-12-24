// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package metal

import (
	"encoding/binary"
	"math"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/metal/mslmap"
)

// Limits of ray queries. The acceleration structure limits are those of a
// structure built without MTLAccelerationStructureUsageExtendedLimits (Apple,
// "MTLAccelerationStructureUsage").
const (
	maxBlasGeometries = 1 << 24
	maxBlasPrimitives = 1 << 28
	maxTlasInstances  = 1 << 24

	// maxScenesPerStage leaves room for the other buffers of a stage: a scene
	// takes one of its 31 buffer slots.
	maxScenesPerStage = 8

	// rayInstanceSize is the size of
	// MTLIndirectAccelerationStructureInstanceDescriptor.
	rayInstanceSize = 72

	// scratchAlignment is a guess on the safe side: Metal names no alignment
	// for the scratch buffer, and each build here starts its own at zero.
	scratchAlignment = 256
)

// rayQuerySystem reports whether the operating system has what a scene is
// built of: instance records that hold the resource ID of their structure
// (macOS 14, iOS 17). The backend asks for macOS 15 or iOS 18 like Rust
// wgpu-hal, the oldest systems it supports.
func rayQuerySystem(platform mslmap.Platform, os mslmap.OSVersion) bool {
	if platform == mslmap.PlatformIOS {
		return os.Major >= 18
	}
	return os.Major >= 15
}

// applyRayQuery fills the feature, limits and alignments of ray queries.
func applyRayQuery(features *gputypes.Features, caps *hal.Capabilities) {
	features.Insert(gputypes.FeatureRayQuery)
	l := &caps.Limits
	l.MaxBlasGeometryCount = maxBlasGeometries
	l.MaxBlasPrimitiveCount = maxBlasPrimitives
	l.MaxTlasInstanceCount = maxTlasInstances
	l.MaxAccelerationStructuresPerShaderStage = maxScenesPerStage
	l.MaxBuffersAndAccelerationStructuresPerShaderStage = l.MaxStorageBuffersPerShaderStage + maxScenesPerStage
	caps.AlignmentsMask.RawTlasInstanceSize = rayInstanceSize
	caps.AlignmentsMask.RayTracingScratchBufferAlignment = scratchAlignment
}

// tlasInstanceToBytes packs an instance as
// MTLIndirectAccelerationStructureInstanceDescriptor, little-endian:
//
//	[0..48)   MTLPackedFloat4x3 transformationMatrix, four columns of three
//	[48..52)  uint32 options
//	[52..56)  uint32 mask
//	[56..60)  uint32 intersectionFunctionTableOffset
//	[60..64)  uint32 userID
//	[64..72)  MTLResourceID accelerationStructureID
//
// This layout is the one with both a user ID, which shaders read as
// instance_custom_data, and the structure itself. The others have an index
// into an array of structures on the descriptor.
//
// Reference: Rust wgpu-hal metal/device.rs tlas_instance_to_bytes.
func tlasInstanceToBytes(instance hal.TlasInstance) []byte {
	buf := make([]byte, 0, rayInstanceSize)
	for column := range 4 {
		for row := range 3 {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(instance.Transform[row*4+column]))
		}
	}
	buf = binary.LittleEndian.AppendUint32(buf, 0) // MTLAccelerationStructureInstanceOptionNone
	buf = binary.LittleEndian.AppendUint32(buf, uint32(instance.Mask))
	buf = binary.LittleEndian.AppendUint32(buf, instance.ShaderBindingTableRecordOffset)
	buf = binary.LittleEndian.AppendUint32(buf, instance.CustomData)
	return binary.LittleEndian.AppendUint64(buf, instance.BlasAddress)
}
