package temporalsr

import (
	"fmt"
	"sync"
	"unsafe"
)

// Some providers must contribute extension names and device features before vkCreate*.
// Only opt in during application startup. Serialize creation through the
// native calls so provider-owned extension lists cannot be freed or mutated.
var startup struct {
	sync.Mutex
	lib  *Library
	path string
}

// PrepareXeSS enables XeSS requirements for subsequent Vulkan instance/device
// creation. Call the returned function after device creation, including on failure.
func PrepareXeSS(path string) (func(), error) { return prepare(path, "trogon_xess_requirements") }

func prepare(path, symbol string) (func(), error) {
	startup.Lock()
	defer startup.Unlock()
	if startup.lib != nil {
		return nil, fmt.Errorf("temporalsr: a provider is already being prepared")
	}
	lib, err := open(path, symbol, 0)
	if err != nil {
		return nil, err
	}
	startup.lib, startup.path = lib, path
	return sync.OnceFunc(func() {
		startup.Lock()
		defer startup.Unlock()
		startup.lib, startup.path = nil, ""
		_ = lib.Close()
	}), nil
}

// VulkanRequirements lets the Vulkan HAL patch a VkInstanceCreateInfo or
// VkDeviceCreateInfo immediately before creation. The caller releases the
// lock as soon as vkCreate* returns.
func VulkanRequirements(info unsafe.Pointer, physical, instance uintptr) (path string, release func(), err error) {
	startup.Lock()
	if startup.lib == nil {
		startup.Unlock()
		return "", func() {}, nil
	}
	return startup.path, startup.Unlock, startup.lib.invoke(info, uint64(physical), uint64(instance))
}
