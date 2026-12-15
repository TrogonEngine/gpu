//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

func TestExactDepthBiasNegotiation(t *testing.T) {
	for _, tc := range []struct {
		name     string
		features *vk.PhysicalDeviceDepthBiasControlFeaturesEXT
		want     bool
	}{
		{"no extension", nil, false},
		{"control only", &vk.PhysicalDeviceDepthBiasControlFeaturesEXT{DepthBiasControl: 1}, false},
		{"exact only", &vk.PhysicalDeviceDepthBiasControlFeaturesEXT{DepthBiasExact: 1}, false},
		{"both", &vk.PhysicalDeviceDepthBiasControlFeaturesEXT{DepthBiasControl: 1, DepthBiasExact: 1}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := extendedFeatureSupport{apiVersion: vkMakeVersion(1, 2, 0), depthBias: tc.features}
			var chain deviceFeatureChain
			head, extensions := s.enable(&chain, 0, false)
			if slices.Contains(extensions, extDepthBiasControl+"\x00") != tc.want {
				t.Fatalf("enabled extensions %v, want depth bias control %v", extensions, tc.want)
			}
			if !tc.want {
				if head != nil || chain.depthBias != (vk.PhysicalDeviceDepthBiasControlFeaturesEXT{}) {
					t.Fatal("chained unsupported depth bias features")
				}
				return
			}
			want := vk.PhysicalDeviceDepthBiasControlFeaturesEXT{
				SType:            vk.StructureTypePhysicalDeviceDepthBiasControlFeaturesExt,
				DepthBiasControl: 1, DepthBiasExact: 1,
			}
			if head != (*uintptr)(unsafe.Pointer(&chain.depthBias)) || chain.depthBias != want {
				t.Fatalf("unexpected device feature chain: %v", chain.depthBias)
			}
		})
	}
}

func TestRasterDepthBias(t *testing.T) {
	for _, tc := range []struct {
		name         string
		exact        bool
		bias         int32
		slope, clamp float32
		wantExact    bool
	}{
		{"disabled", true, 0, 0, 0, false},
		{"slope only", true, 0, 2, 0.1, false},
		{"fallback", false, 16384, 1, 0.4, false},
		{"positive", true, 16384, 0, 0.4, true},
		{"negative", true, -16384, -1, -0.1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var pinner runtime.Pinner
			defer pinner.Unpin()
			clip := vk.PipelineRasterizationDepthClipStateCreateInfoEXT{SType: vk.StructureTypePipelineRasterizationDepthClipStateCreateInfoExt}
			tail := (*uintptr)(unsafe.Pointer(&clip))
			state := vk.PipelineRasterizationStateCreateInfo{PNext: tail}
			depth := hal.DepthStencilState{DepthBias: tc.bias, DepthBiasSlopeScale: tc.slope, DepthBiasClamp: tc.clamp}
			d := Device{depthBiasExact: tc.exact}
			d.setDepthBias(&state, &depth, &pinner)
			if state.DepthBiasEnable != boolToVk(tc.bias != 0 || tc.slope != 0) ||
				state.DepthBiasConstantFactor != float32(tc.bias) || state.DepthBiasSlopeFactor != tc.slope || state.DepthBiasClamp != tc.clamp {
				t.Fatalf("unexpected depth bias: %+v", state)
			}
			if !tc.wantExact {
				if state.PNext != tail {
					t.Fatal("modified rasterization chain without exact constant bias")
				}
				return
			}
			if state.PNext == nil || state.PNext == tail {
				t.Fatal("missing depth bias representation")
			}
			info := (*vk.DepthBiasRepresentationInfoEXT)(unsafe.Pointer(state.PNext))
			if info.SType != vk.StructureTypeDepthBiasRepresentationInfoExt || info.PNext != tail ||
				info.DepthBiasExact != 1 || info.DepthBiasRepresentation != vk.DepthBiasRepresentationLeastRepresentableValueFormatExt {
				t.Fatalf("unexpected depth bias representation: %+v", info)
			}
		})
	}
}
