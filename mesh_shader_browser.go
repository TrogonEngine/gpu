//go:build js && wasm

package wgpu

// DrawMeshTasks does nothing: no browser has FeatureMeshShader.
func (p *RenderPassEncoder) DrawMeshTasks(x, y, z uint32) {}

// DrawMeshTasksIndirect does nothing: no browser has FeatureMeshShader.
func (p *RenderPassEncoder) DrawMeshTasksIndirect(buffer *Buffer, offset uint64) {}

// MultiDrawMeshTasksIndirect does nothing: no browser has FeatureMeshShader.
func (p *RenderPassEncoder) MultiDrawMeshTasksIndirect(buffer *Buffer, offset uint64, drawCount uint32) {
}

// MeshLimits returns zeros: no browser has FeatureMeshShader.
func (d *Device) MeshLimits() MeshLimits { return MeshLimits{} }
