//go:build trogonnative && trogonwords && !android && (amd64 || arm64)

package vk

import "runtime/native"

const useWordCalls = true

type registerCall = native.RegisterCall
type voidCall = native.VoidCall
type eightCall = native.EightCall
