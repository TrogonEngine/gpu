//go:build !amd64 && !arm64

// SPDX-License-Identifier: MIT

package teststack

import "unsafe"

// Position uses a local marker on architectures without a native probe.
// This fallback cannot detect relocation with -d=checkptr=2.
//
//go:noinline
func Position() uintptr {
	var marker byte
	return uintptr(unsafe.Pointer(&marker))
}
