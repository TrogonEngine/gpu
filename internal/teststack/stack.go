// Package teststack supplies extra stack space for tests that deliberately
// fault on Windows. It does not recover or change the tested panic.
package teststack

import "runtime"

// BeforeFault grows the current goroutine's stack before triggering a
// hardware fault. Windows exception dispatch can exhaust a fresh 8 KiB
// stack before the Go runtime reaches the test's recover handler.
func BeforeFault() {
	if runtime.GOOS == "windows" {
		grow()
	}
}

//go:noinline
func grow() {
	var space [32 << 10]byte
	runtime.KeepAlive(&space)
}
