//go:build (linux || darwin || freebsd || netbsd) && (amd64 || arm64) && !(android && amd64)

// SPDX-License-Identifier: MIT

package vk

import (
	"runtime/native"
	"unsafe"
)

var vulkanLib *native.Library

func openVulkan(name string) (unsafe.Pointer, error) {
	lib, err := native.Open(name)
	if err != nil {
		return nil, err
	}
	addr, err := lib.Lookup("vkGetInstanceProcAddr")
	if err != nil {
		_ = lib.Close()
		return nil, err
	}
	vulkanLib = lib
	return addr, nil
}

func resolveProc(fn unsafe.Pointer, handle uint64, name string) unsafe.Pointer {
	result, _ := vulkanLib.ProcAddress(fn, uintptr(handle), name)
	return result
}

func closeVulkan() error {
	err := vulkanLib.Close()
	if err == nil {
		vulkanLib = nil
	}
	return err
}
