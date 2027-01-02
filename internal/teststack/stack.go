// Package teststack helps tests grow and observe the goroutine stack.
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
