//go:build android && arm64

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import "github.com/trogonengine/gpu/internal/hal"

func init() {
	hal.RegisterBackend(Backend{})
}
