//go:build !(js && wasm) && (!trogonnative || !trogonimmediate || !linux || android || (!amd64 && !arm64))

package vk

// SingleCalls disables multi-command native transitions.
const SingleCalls = false

func (l *CmdList) flushRecorded() { l.flushBatch() }
