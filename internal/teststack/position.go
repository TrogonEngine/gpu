//go:build amd64 || arm64

// SPDX-License-Identifier: MIT

package teststack

// Position samples the stack pointer. Only compare samples taken in the
// same frame for equality. Never dereference the returned value.
//
// Converting a local address to unsafe.Pointer would move that local to
// the heap under -d=checkptr=2 and conceal stack relocation.
func Position() uintptr
