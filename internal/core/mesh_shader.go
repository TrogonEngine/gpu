//go:build !(js && wasm)

package core

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/nativefeature"
	"github.com/trogonengine/gpu/internal/pipeconst"
	"github.com/trogonengine/shader/ir"
)

// Shader stages of a mesh pipeline, for the packages that core is the way to.
const (
	ShaderStageTask = nativefeature.ShaderStageTask
	ShaderStageMesh = nativefeature.ShaderStageMesh
)

// MeshLimits returns the limits of mesh pipelines, or zeros without
// nativefeature.MeshShader.
func (d *Device) MeshLimits() hal.MeshLimits {
	if !d.Features.Contains(nativefeature.MeshShader) {
		return hal.MeshLimits{}
	}
	guard := d.snatchLock.Read()
	defer guard.Release()
	if raw := d.Raw(guard); raw != nil {
		if mesh, ok := raw.(hal.MeshDevice); ok {
			return mesh.MeshLimits()
		}
	}
	return hal.MeshLimits{}
}

// ValidateStageVisibility refuses the stages of a mesh pipeline in a layout on
// a device without them.
func ValidateStageVisibility(stages gputypes.ShaderStages, features gputypes.Features, resource string) error {
	if stages&(nativefeature.ShaderStageTask|nativefeature.ShaderStageMesh) == 0 {
		return nil
	}
	return RequireFeature(features, nativefeature.MeshShader, resource)
}

// validateMeshState checks the part of a mesh pipeline that its descriptor
// alone tells.
func validateMeshState(desc *hal.RenderPipelineDescriptor, features gputypes.Features) error {
	if err := RequireFeature(features, nativefeature.MeshShader, "CreateRenderPipeline"); err != nil {
		return err
	}
	mesh := desc.Mesh
	fail := func(why string) error {
		return fmt.Errorf("wgpu: CreateRenderPipeline %q: %s", desc.Label, why)
	}
	switch {
	case desc.Vertex.Module != nil || len(desc.Vertex.Buffers) != 0:
		return fail("a mesh pipeline has no vertex stage and no vertex buffers")
	case mesh.Module == nil || mesh.EntryPoint == "":
		return fail("the mesh stage needs a module and an entry point")
	case mesh.Task != nil && (mesh.Task.Module == nil || mesh.Task.EntryPoint == ""):
		return fail("the task stage needs a module and an entry point")
	case desc.Primitive.StripIndexFormat != nil:
		return fail("a mesh pipeline has no strips")
	}
	stages := []map[string]float64{mesh.Constants}
	if mesh.Task != nil {
		stages = append(stages, mesh.Task.Constants)
	}
	for _, constants := range stages {
		if err := pipeconst.Validate(constants); err != nil {
			return fail(err.Error())
		}
	}
	return nil
}

// ValidateMeshShader checks an entry point of a mesh pipeline against the
// limits of the device. storage is its workgroup memory in bytes, and payload
// the size of the task payload it declares.
func ValidateMeshShader(module *ir.Module, ep *ir.EntryPoint, storage uint64, limits hal.MeshLimits) (payload uint32, err error) {
	size, invocations := limits.MaxMeshWorkgroupSize, limits.MaxMeshInvocations
	memory, together := limits.MaxMeshWorkgroupStorageSize, limits.MaxMeshMemorySize
	if ep.Stage == ir.StageTask {
		size, invocations = limits.MaxTaskWorkgroupSize, limits.MaxTaskInvocations
		memory, together = limits.MaxTaskWorkgroupStorageSize, limits.MaxTaskMemorySize
	}
	total := uint64(1)
	for i, n := range ep.Workgroup {
		if n == 0 || n > size[i] {
			return 0, fmt.Errorf("entry point %q: workgroup size %v is not within %v", ep.Name, ep.Workgroup, size)
		}
		total *= uint64(n)
	}
	if total > uint64(invocations) {
		return 0, fmt.Errorf("entry point %q: %d invocations in a workgroup, and the most is %d", ep.Name, total, invocations)
	}
	if storage > uint64(memory) {
		return 0, fmt.Errorf("entry point %q: %d bytes of workgroup memory, and the most is %d", ep.Name, storage, memory)
	}
	if mi := ep.MeshInfo; mi != nil && (mi.MaxVertices > limits.MaxMeshVertices || mi.MaxPrimitives > limits.MaxMeshPrimitives) {
		return 0, fmt.Errorf("entry point %q: an output of %d vertices and %d primitives, and the most is %d and %d", ep.Name,
			mi.MaxVertices, mi.MaxPrimitives, limits.MaxMeshVertices, limits.MaxMeshPrimitives)
	}
	if ep.TaskPayload != nil {
		var layouter ir.Layouter
		if err := layouter.Update(module); err != nil {
			return 0, err
		}
		payload = layouter.Layout(module.GlobalVariables[*ep.TaskPayload].Type).Size
		if payload > limits.MaxTaskPayloadSize {
			return 0, fmt.Errorf("entry point %q: a task payload of %d bytes, and the most is %d", ep.Name, payload, limits.MaxTaskPayloadSize)
		}
	}
	// The hardware keeps both in one memory, which can be smaller than the two
	// limits together.
	if storage+uint64(payload) > uint64(together) {
		return 0, fmt.Errorf("entry point %q: %d bytes of workgroup memory and task payload together, and the most is %d", ep.Name, storage+uint64(payload), together)
	}
	return payload, nil
}

// MeshDraw is the most workgroups a draw with one mesh pipeline may start. It
// is zero for a pipeline with a vertex stage.
type MeshDraw struct {
	PerAxis [3]uint32
	Total   uint32
}

// Validate checks the counts of a direct draw.
func (m MeshDraw) Validate(x, y, z uint32) error {
	n := [3]uint32{x, y, z}
	for i := range n {
		if n[i] > m.PerAxis[i] {
			return fmt.Errorf("%v workgroups, and the most along each axis is %v", n, m.PerAxis)
		}
	}
	// The product of two is within 64 bits, and only needs the third when it
	// is itself within the limit.
	if xy := uint64(x) * uint64(y); z != 0 && (xy > uint64(m.Total) || xy*uint64(z) > uint64(m.Total)) {
		return fmt.Errorf("%v workgroups, and the most altogether is %d", n, m.Total)
	}
	return nil
}

// DrawMeshTasks draws with a mesh pipeline. The caller has checked the counts.
func (p *CoreRenderPassEncoder) DrawMeshTasks(x, y, z uint32) {
	if p.ended || p.raw == nil {
		return
	}
	if raw, ok := p.raw.(hal.MeshEncoder); ok {
		raw.DrawMeshTasks(x, y, z)
	}
}

// DrawMeshTasksIndirect draws with a mesh pipeline and the counts in buffer.
func (p *CoreRenderPassEncoder) DrawMeshTasksIndirect(buffer *Buffer, offset uint64, drawCount uint32) {
	if p.ended || drawCount == 0 {
		return
	}
	p.recordIndirectUsage("DrawMeshTasksIndirect", buffer)
	if p.raw == nil || buffer == nil {
		return
	}
	guard := p.device.snatchLock.Read()
	defer guard.Release()
	raw, ok := p.raw.(hal.MeshEncoder)
	if halBuffer := buffer.Raw(guard); ok && halBuffer != nil {
		raw.DrawMeshTasksIndirect(halBuffer, offset, drawCount)
	}
}
