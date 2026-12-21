//go:build linux && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package gl

import (
	"testing"
	"unsafe"
)

// noProcs is a proc loader of a driver that exports nothing.
func noProcs(string) unsafe.Pointer { return nil }

// TestGetProcAddrEither: the first name the loader finds wins.
func TestGetProcAddrEither(t *testing.T) {
	var fn byte
	loader := func(name string) unsafe.Pointer {
		if name == "glPushDebugGroupKHR" {
			return unsafe.Pointer(&fn)
		}
		return nil
	}
	if got := getProcAddrEither(loader, "glPushDebugGroup", "glPushDebugGroupKHR"); got != unsafe.Pointer(&fn) {
		t.Fatalf("getProcAddrEither = %p, want the KHR entry point", got)
	}
	if got := getProcAddrEither(loader, "glPopDebugGroup"); got != nil {
		t.Fatalf("getProcAddrEither = %p, want nil", got)
	}
}
