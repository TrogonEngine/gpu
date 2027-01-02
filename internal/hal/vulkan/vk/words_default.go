//go:build !(js && wasm) && (!trogonnative || !trogonwords || !linux || android || (!amd64 && !arm64))

package vk

import "unsafe"

// The generator folds these branches away on portable builds.
const useWordCalls = false

type registerCall struct {
	Entry unsafe.Pointer
	Args  [6]uintptr
}
type voidCall struct {
	PC   uintptr
	Args [10]uintptr
}

func (*registerCall) Invoke() (int32, error) { panic("word calls disabled") }
func (*voidCall) Invoke() bool               { panic("word calls disabled") }

type eightCall struct {
	Entry unsafe.Pointer
	Args  [8]uintptr
}

func (*eightCall) Invoke() bool { panic("word calls disabled") }
