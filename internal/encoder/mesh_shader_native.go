//go:build !(js && wasm)

package encoder

import (
	"errors"
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/indirect"
	"github.com/trogonengine/gpu/internal/resource"
)

var (
	errMeshPipeline   = errors.New("a mesh pipeline draws with DrawMeshTasks")
	errVertexPipeline = errors.New("the pipeline has no mesh stage")
)

// DrawMeshTasks draws with a mesh pipeline.
func (p *RenderPassEncoder) DrawMeshTasks(x, y, z uint32) {
	if !p.validateMeshDraw("DrawMeshTasks") {
		return
	}
	if err := p.pipeline.MeshDraw().Validate(x, y, z); err != nil {
		p.encoder.SetError(fmt.Errorf("wgpu: RenderPass.DrawMeshTasks: %w", err))
		return
	}
	p.flushBindGroups()
	p.core.DrawMeshTasks(x, y, z)
}

// DrawMeshTasksIndirect draws with a mesh pipeline drawCount times, with the
// workgroup counts in buffer.
func (p *RenderPassEncoder) DrawMeshTasksIndirect(buffer *resource.Buffer, offset uint64, drawCount uint32) {
	const name = "DrawMeshTasksIndirect"
	if drawCount == 0 || !p.validateMeshDraw(name) {
		return
	}
	if err := p.checkMeshIndirect(buffer, offset, drawCount); err != nil {
		p.encoder.SetError(fmt.Errorf("wgpu: RenderPass.%s: %w", name, err))
		return
	}
	p.trackIndirect(buffer)
	p.flushBindGroups()
	p.core.DrawMeshTasksIndirect(buffer.CoreBuffer(), offset, drawCount)
}

func (p *RenderPassEncoder) checkMeshIndirect(buffer *resource.Buffer, offset uint64, drawCount uint32) error {
	switch {
	case buffer == nil:
		return errors.New("buffer is nil")
	case buffer.Usage()&gputypes.BufferUsageIndirect == 0:
		return fmt.Errorf("buffer %q missing BufferUsageIndirect usage: %w", buffer.Label(), core.ErrDrawIndirectBufferUsage)
	case offset%4 != 0:
		return fmt.Errorf("offset %d is not 4-byte aligned: %w", offset, core.ErrDrawIndirectOffsetAlignment)
	case !indirect.RangeFits(buffer.Size(), offset, indirect.DrawMeshTasksIndirectRecordSize, drawCount):
		return fmt.Errorf("offset %d + %d draw(s) exceeds buffer size %d: %w", offset, drawCount, buffer.Size(), core.ErrDrawIndirectBufferOverrun)
	case drawCount > 1:
		return core.RequireFeature(p.encoder.device.Features(), gputypes.FeatureMultiDrawIndirect, "MultiDrawMeshTasksIndirect")
	}
	return nil
}

func (p *RenderPassEncoder) validateMeshDraw(method string) bool {
	if p.pipelineSet && !p.meshPipeline {
		p.encoder.SetError(fmt.Errorf("wgpu: RenderPass.%s: %w", method, errVertexPipeline))
		return false
	}
	return p.validateReady(method)
}
