//go:build !(js && wasm)

package vk

// DrawMeshTasks calls or records vkCmdDrawMeshTasksEXT. The device must have
// enabled VK_EXT_mesh_shader.
func (l *CmdList) DrawMeshTasks(cb CommandBuffer, x, y, z uint32) {
	if !l.hold {
		l.cmds.CmdDrawMeshTasksEXT(cb, x, y, z)
		return
	}
	r := l.scalarRecord(opDrawMeshTasks, cb)
	r.args = [7]uint64{uint64(x), uint64(y), uint64(z)}
}

// DrawMeshTasksIndirect calls or records vkCmdDrawMeshTasksIndirectEXT.
func (l *CmdList) DrawMeshTasksIndirect(cb CommandBuffer, buffer Buffer, offset DeviceSize, drawCount, stride uint32) {
	if !l.hold {
		l.cmds.CmdDrawMeshTasksIndirectEXT(cb, buffer, offset, drawCount, stride)
		return
	}
	r := l.scalarRecord(opDrawMeshTasksIndirect, cb)
	r.args = [7]uint64{uint64(buffer), uint64(offset), uint64(drawCount), uint64(stride)}
}
