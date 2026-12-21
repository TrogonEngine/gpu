//go:build windows && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package gl

import "testing"

// noProcs is a proc loader of a driver that exports nothing.
func noProcs(string) uintptr { return 0 }

// TestGetProcAddrEither: the first name the loader finds wins.
func TestGetProcAddrEither(t *testing.T) {
	loader := func(name string) uintptr {
		if name == "glPushDebugGroupKHR" {
			return 42
		}
		return 0
	}
	if got := getProcAddrEither(loader, "glPushDebugGroup", "glPushDebugGroupKHR"); got != 42 {
		t.Fatalf("getProcAddrEither = %d, want the KHR entry point", got)
	}
	if got := getProcAddrEither(loader, "glPopDebugGroup"); got != 0 {
		t.Fatalf("getProcAddrEither = %d, want 0", got)
	}
}
