//go:build !(js && wasm)

package vk

import "unsafe"

// PushConstants calls or records vkCmdPushConstants with data, which the
// list copies: the caller's slice need not outlive the call. data must fit
// a chunk's data words (cmdChunkWords); push constants take at most a few
// hundred bytes (maxPushConstantsSize).
func (l *CmdList) PushConstants(cb CommandBuffer, layout PipelineLayout, stages ShaderStageFlags, offset uint32, data []byte) {
	if len(data) == 0 {
		return
	}
	if !l.hold {
		d := &l.direct
		d.pushData = append(d.pushData[:0], data...)
		l.cmds.CmdPushConstants(cb, layout, stages, offset, uint32(len(data)), (*uintptr)(unsafe.Pointer(&d.pushData[0])))
		return
	}
	r, words := l.record(opPushConstants, cb, (len(data)+7)/8)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), len(data)), data)
	r.args = [7]uint64{uint64(layout), uint64(uint32(stages)), uint64(offset), uint64(len(data))}
}
