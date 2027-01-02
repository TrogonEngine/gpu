//go:build amd64 || arm64

// SPDX-License-Identifier: MIT

package teststack

import "testing"

func TestPosition(t *testing.T) {
	done := make(chan [3]uintptr)
	go func() {
		before := Position()
		again := Position()
		grow()
		done <- [3]uintptr{before, again, Position()}
	}()
	p := <-done
	if p[0] == 0 || p[0] != p[1] || p[1] == p[2] {
		t.Fatalf("expected two equal positions followed by relocation, got %x", p)
	}
}
