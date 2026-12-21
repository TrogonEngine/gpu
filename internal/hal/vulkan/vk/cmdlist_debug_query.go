//go:build !(js && wasm)

package vk

import "unsafe"

// Debug labels (VK_EXT_debug_utils) and queries in a CmdList: a render pass
// held by the list records them with its other commands, so they reach the
// command buffer in order.

// maxDebugLabelBytes bounds the label a list copies (the rest is cut), so a
// label always fits a chunk's data words next to its other records.
const maxDebugLabelBytes = 1023

// labelWords is the number of data words a label record takes: the
// DebugUtilsLabelEXT and the NUL-terminated name after it.
func labelWords(name string) int {
	return wordsOf[DebugUtilsLabelEXT]() + (len(name)+1+7)/8
}

// clipLabel cuts a label to maxDebugLabelBytes.
func clipLabel(name string) string {
	if len(name) > maxDebugLabelBytes {
		return name[:maxDebugLabelBytes]
	}
	return name
}

// HasDebugLabels reports whether the command buffer label functions of
// VK_EXT_debug_utils are loaded (LoadDebugLabels).
func (c *Commands) HasDebugLabels() bool {
	return c.cmdBeginDebugUtilsLabelEXT != nil && c.cmdEndDebugUtilsLabelEXT != nil &&
		c.cmdInsertDebugUtilsLabelEXT != nil
}

// LoadDebugLabels loads vkCmdBeginDebugUtilsLabelEXT,
// vkCmdEndDebugUtilsLabelEXT and vkCmdInsertDebugUtilsLabelEXT. Call it only
// for an instance created with VK_EXT_debug_utils enabled: the functions of
// an extension that is not enabled must not be called. Like the other
// debug_utils functions they come from vkGetInstanceProcAddr (see
// LoadInstance).
func (c *Commands) LoadDebugLabels(instance Instance) {
	c.cmdBeginDebugUtilsLabelEXT = GetInstanceProcAddr(instance, "vkCmdBeginDebugUtilsLabelEXT")
	c.cmdEndDebugUtilsLabelEXT = GetInstanceProcAddr(instance, "vkCmdEndDebugUtilsLabelEXT")
	c.cmdInsertDebugUtilsLabelEXT = GetInstanceProcAddr(instance, "vkCmdInsertDebugUtilsLabelEXT")
}

// directLabel fills the list's direct label from name and returns it, for a
// call made at once.
func (l *CmdList) directLabel(name string) *DebugUtilsLabelEXT {
	d := &l.direct
	d.labelName = append(append(d.labelName[:0], name...), 0)
	d.label = DebugUtilsLabelEXT{
		SType:      StructureTypeDebugUtilsLabelExt,
		PLabelName: uintptr(unsafe.Pointer(&d.labelName[0])),
	}
	return &d.label
}

// recordLabel records op with the label struct and its name in the data
// words; the name pointer is set when the record is replayed.
func (l *CmdList) recordLabel(op cmdOp, cb CommandBuffer, name string) {
	_, data := l.record(op, cb, labelWords(name))
	*at[DebugUtilsLabelEXT](data, 0) = DebugUtilsLabelEXT{SType: StructureTypeDebugUtilsLabelExt}
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(&data[wordsOf[DebugUtilsLabelEXT]()])), len(name)+1)
	copy(bytes, name) // the data words are zeroed: the last byte stays NUL
}

// BeginDebugLabel calls or records vkCmdBeginDebugUtilsLabelEXT.
func (l *CmdList) BeginDebugLabel(cb CommandBuffer, name string) {
	name = clipLabel(name)
	if !l.hold {
		l.cmds.CmdBeginDebugUtilsLabelEXT(cb, l.directLabel(name))
		return
	}
	l.recordLabel(opBeginDebugLabel, cb, name)
}

// EndDebugLabel calls or records vkCmdEndDebugUtilsLabelEXT.
func (l *CmdList) EndDebugLabel(cb CommandBuffer) {
	if !l.hold {
		l.cmds.CmdEndDebugUtilsLabelEXT(cb)
		return
	}
	l.record(opEndDebugLabel, cb, 0)
}

// InsertDebugLabel calls or records vkCmdInsertDebugUtilsLabelEXT.
func (l *CmdList) InsertDebugLabel(cb CommandBuffer, name string) {
	name = clipLabel(name)
	if !l.hold {
		l.cmds.CmdInsertDebugUtilsLabelEXT(cb, l.directLabel(name))
		return
	}
	l.recordLabel(opInsertDebugLabel, cb, name)
}

// BeginQuery calls or records vkCmdBeginQuery.
func (l *CmdList) BeginQuery(cb CommandBuffer, pool QueryPool, query uint32, flags QueryControlFlags) {
	if !l.hold {
		l.cmds.CmdBeginQuery(cb, pool, query, flags)
		return
	}
	r := l.scalarRecord(opBeginQuery, cb)
	r.args = [7]uint64{uint64(pool), uint64(query), uint64(uint32(flags))}
}

// EndQuery calls or records vkCmdEndQuery.
func (l *CmdList) EndQuery(cb CommandBuffer, pool QueryPool, query uint32) {
	if !l.hold {
		l.cmds.CmdEndQuery(cb, pool, query)
		return
	}
	r := l.scalarRecord(opEndQuery, cb)
	r.args = [7]uint64{uint64(pool), uint64(query)}
}

// fillLabelCall points a label record's struct at its name and returns the
// struct's address.
func fillLabelCall(r *cmdRecord, data []uint64) uintptr {
	label := at[DebugUtilsLabelEXT](data, r.data)
	label.PLabelName = uintptr(unsafe.Pointer(&data[r.data+uint32(wordsOf[DebugUtilsLabelEXT]())]))
	return uintptr(unsafe.Pointer(label))
}
