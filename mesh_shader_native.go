//go:build !(js && wasm)

package wgpu

import "github.com/trogonengine/gpu/internal/hal"

// DrawMeshTasks starts x*y*z workgroups of the mesh pipeline that is set: of
// its task stage, or of its mesh stage when it has none.
func (p *RenderPassEncoder) DrawMeshTasks(x, y, z uint32) {
	p.impl.DrawMeshTasks(x, y, z)
}

// DrawMeshTasksIndirect is DrawMeshTasks with the three counts, each a uint32,
// read from buffer at offset. The counts have to be within MeshLimits.
func (p *RenderPassEncoder) DrawMeshTasksIndirect(buffer *Buffer, offset uint64) {
	p.MultiDrawMeshTasksIndirect(buffer, offset, 1)
}

// MultiDrawMeshTasksIndirect does drawCount indirect draws whose counts follow
// each other in buffer, 12 bytes each. More than one needs
// FeatureMultiDrawIndirect.
func (p *RenderPassEncoder) MultiDrawMeshTasksIndirect(buffer *Buffer, offset uint64, drawCount uint32) {
	p.impl.DrawMeshTasksIndirect(encoderBuffer(buffer), offset, drawCount)
}

// MeshLimits returns the limits of mesh pipelines, all zero without
// FeatureMeshShader.
func (d *Device) MeshLimits() MeshLimits {
	return MeshLimits(d.impl.MeshLimits())
}

func (s *MeshState) toHAL() *hal.MeshState {
	if s == nil {
		return nil
	}
	out := &hal.MeshState{
		EntryPoint:                    s.EntryPoint,
		Constants:                     s.Constants,
		ZeroInitializeWorkgroupMemory: s.ZeroInitializeWorkgroupMemory == nil || *s.ZeroInitializeWorkgroupMemory,
	}
	if s.Module != nil && s.Module.impl != nil {
		out.Module = s.Module.impl.HAL()
	}
	if s.Task != nil {
		out.Task = &hal.TaskState{EntryPoint: s.Task.EntryPoint, Constants: s.Task.Constants}
		if s.Task.Module != nil && s.Task.Module.impl != nil {
			out.Task.Module = s.Task.Module.impl.HAL()
		}
	}
	return out
}
