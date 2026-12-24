//go:build !(js && wasm)

// SPDX-License-Identifier: MIT

package vulkan

import (
	"fmt"
	"runtime"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/vulkan/vk"
)

// reservedDescriptors is the room left for the ordinary bindings of a pipeline
// under the limits MaxBindingArrayTextures reads.
const reservedDescriptors = 256

// MaxBindingArrayTextures implements hal.BindingArrayDevice. The limits are the
// ones for sets that are never updated while bound.
func (d *Device) MaxBindingArrayTextures() uint32 {
	var props vk.PhysicalDeviceProperties
	d.instance.cmds.GetPhysicalDeviceProperties(d.physicalDevice, &props)
	l := &props.Limits
	room := min(l.MaxPerStageDescriptorSampledImages, l.MaxDescriptorSetSampledImages, l.MaxPerStageResources, 1<<20)
	if room <= reservedDescriptors {
		return 0
	}
	return room - reservedDescriptors
}

// bindingCount returns how many descriptors a layout entry holds.
func bindingCount(arrays []hal.BindingArray, binding uint32) uint32 {
	for _, a := range arrays {
		if a.Binding == binding {
			return a.Count
		}
	}
	return 1
}

// writeTextureArrays fills every descriptor of the array bindings of a new set.
// The slots after the last view repeat the first view: the set then has no
// empty descriptor, which a shader may only leave unread with the
// descriptorBindingPartiallyBound feature.
func (d *Device) writeTextureArrays(set vk.DescriptorSet, arrays []hal.TextureArray, declared []hal.BindingArray) {
	for _, a := range arrays {
		infos := make([]vk.DescriptorImageInfo, bindingCount(declared, a.Binding))
		for i := range infos {
			view := a.Views[0]
			if i < len(a.Views) {
				view = a.Views[i]
			}
			infos[i] = vk.DescriptorImageInfo{ImageView: vk.ImageView(view), ImageLayout: vk.ImageLayoutShaderReadOnlyOptimal}
		}
		write := vk.WriteDescriptorSet{
			SType:           vk.StructureTypeWriteDescriptorSet,
			DstSet:          set,
			DstBinding:      a.Binding,
			DescriptorCount: uint32(len(infos)), //nolint:gosec // a uint32 count made it
			DescriptorType:  vk.DescriptorTypeSampledImage,
			PImageInfo:      &infos[0],
		}
		vkUpdateDescriptorSets(d.cmds, d.handle, 1, &write, 0, nil)
		runtime.KeepAlive(infos)
	}
}

// allocateDedicated makes a pool with room for exactly one set of layout and
// allocates that set. a.mu is held.
func (a *DescriptorAllocator) allocateDedicated(layout vk.DescriptorSetLayout, counts DescriptorCounts) (vk.DescriptorSet, *DescriptorPool, error) {
	var sizes []vk.DescriptorPoolSize
	for _, s := range []vk.DescriptorPoolSize{
		{Type: vk.DescriptorTypeSampler, DescriptorCount: counts.Samplers},
		{Type: vk.DescriptorTypeSampledImage, DescriptorCount: counts.SampledImages},
		{Type: vk.DescriptorTypeStorageImage, DescriptorCount: counts.StorageImages},
		{Type: vk.DescriptorTypeUniformBuffer, DescriptorCount: counts.UniformBuffers},
		{Type: vk.DescriptorTypeStorageBuffer, DescriptorCount: counts.StorageBuffers},
		{Type: vk.DescriptorTypeUniformBufferDynamic, DescriptorCount: counts.UniformBuffersDynamic},
		{Type: vk.DescriptorTypeStorageBufferDynamic, DescriptorCount: counts.StorageBuffersDynamic},
		{Type: vk.DescriptorTypeAccelerationStructureKhr, DescriptorCount: counts.AccelerationStructures},
	} {
		if s.DescriptorCount > 0 {
			sizes = append(sizes, s)
		}
	}
	info := vk.DescriptorPoolCreateInfo{
		SType:         vk.StructureTypeDescriptorPoolCreateInfo,
		MaxSets:       1,
		PoolSizeCount: uint32(len(sizes)), //nolint:gosec // at most eight
		PPoolSizes:    &sizes[0],
	}
	pool := &DescriptorPool{maxSets: 1, dedicated: true}
	if result := vkCreateDescriptorPool(a.cmds, a.device, &info, nil, &pool.handle); result != vk.Success {
		return 0, nil, fmt.Errorf("vkCreateDescriptorPool for %d descriptors failed: %d", counts.Total(), result)
	}
	set, err := a.allocateFromPool(pool, layout)
	if err != nil {
		vkDestroyDescriptorPool(a.cmds, a.device, pool.handle, nil)
		return 0, nil, err
	}
	pool.allocatedSets = 1
	if a.dedicated == nil {
		a.dedicated = make(map[*DescriptorPool]struct{})
	}
	a.dedicated[pool] = struct{}{}
	a.setObjectName(vk.ObjectTypeDescriptorPool, uint64(pool.handle), "DescriptorPool(texture array)")
	return set, pool, nil
}
