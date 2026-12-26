// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package metal

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/metal/mslmap"
)

// TestInstanceRecord compares each field of a record with its place in
// Apple's MTLIndirectAccelerationStructureInstanceDescriptor. A scene built
// from a wrong layout does not fail, it traces nothing.
func TestInstanceRecord(t *testing.T) {
	record := tlasInstanceToBytes(hal.TlasInstance{
		Transform:                      [12]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
		CustomData:                     0xabcdef,
		Mask:                           0x5a,
		BlasAddress:                    0x1122334455667788,
		ShaderBindingTableRecordOffset: 7,
	})
	if len(record) != 72 {
		t.Fatalf("a record has %d bytes, want 72", len(record))
	}
	// Columns, from a matrix given in rows.
	for i, want := range []float32{1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12} {
		if got := math.Float32frombits(binary.LittleEndian.Uint32(record[4*i:])); got != want {
			t.Errorf("transform value %d is %v, want %v", i, got, want)
		}
	}
	for _, f := range []struct {
		name   string
		offset int
		want   uint32
	}{
		{"options", 48, 0},
		{"mask", 52, 0x5a},
		{"intersectionFunctionTableOffset", 56, 7},
		{"userID", 60, 0xabcdef},
	} {
		if got := binary.LittleEndian.Uint32(record[f.offset:]); got != f.want {
			t.Errorf("%s is %#x, want %#x", f.name, got, f.want)
		}
	}
	if got := binary.LittleEndian.Uint64(record[64:]); got != 0x1122334455667788 {
		t.Errorf("accelerationStructureID is %#x", got)
	}
}

func TestRayQuerySystem(t *testing.T) {
	for _, c := range []struct {
		platform mslmap.Platform
		major    int
		want     bool
	}{
		{mslmap.PlatformMacOS, 14, false},
		{mslmap.PlatformMacOS, 15, true},
		{mslmap.PlatformMacOS, 26, true},
		{mslmap.PlatformIOS, 17, false},
		{mslmap.PlatformIOS, 18, true},
	} {
		if got := rayQuerySystem(c.platform, mslmap.OSVersion{Major: c.major}); got != c.want {
			t.Errorf("platform %d, version %d: %v, want %v", c.platform, c.major, got, c.want)
		}
	}
}

// TestRayQueryCapabilities: the device refuses a scene without these limits.
func TestRayQueryCapabilities(t *testing.T) {
	var features gputypes.Features
	caps := hal.Capabilities{Limits: gputypes.Limits{MaxStorageBuffersPerShaderStage: 8}}
	applyRayQuery(&features, &caps)
	l := caps.Limits
	if !features.Contains(gputypes.FeatureRayQuery) || l.MaxBlasGeometryCount == 0 || l.MaxBlasPrimitiveCount == 0 ||
		l.MaxTlasInstanceCount == 0 || l.MaxAccelerationStructuresPerShaderStage == 0 ||
		l.MaxBuffersAndAccelerationStructuresPerShaderStage != 16 {
		t.Errorf("features %v, limits %+v", features, l)
	}
	if got := int(caps.AlignmentsMask.RawTlasInstanceSize); got != len(tlasInstanceToBytes(hal.TlasInstance{})) {
		t.Errorf("the adapter gives records of %d bytes", got)
	}
}
