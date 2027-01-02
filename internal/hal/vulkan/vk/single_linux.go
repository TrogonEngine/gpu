//go:build trogonnative && trogonimmediate && !android && (amd64 || arm64)

package vk

import (
	"runtime"
	"runtime/native"
)

// SingleCalls disables multi-command native transitions.
const SingleCalls = true

// Occlusion queries require ordering the reset before the render pass.
// Replay each deferred instruction in its own runtime transition.
func (l *CmdList) flushRecorded() {
	var entry native.BatchCall
	for _, chunk := range l.chunks[:l.cur+1] {
		for i := range chunk.recs[:chunk.n] {
			if l.fillCall(&entry, &chunk.recs[i], chunk.data[:]) {
				call := native.EightCall{Entry: entry.Fn, Args: entry.Args}
				call.Invoke()
			}
		}
	}
	runtime.KeepAlive(l.chunks)
}
