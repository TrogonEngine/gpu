//go:build !(js && wasm)

package device

import (
	"errors"
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
)

func (d *Device) SupportsRayPipeline() bool {
	if d == nil || d.Core() == nil || d.IsReleased() || !d.Features().Contains(gputypes.FeatureRayQuery) {
		return false
	}
	p, ok := d.HALDevice().(hal.RayPipelineDevice)
	_, queued := d.HALQueue().(rayBuildQueueAPI)
	return ok && queued && p.SupportsRayPipeline()
}

func validateRayBatch(rays [][8]float32) (uint32, error) {
	count := len(rays)
	if count > 1<<20 {
		return 0, errors.New("wgpu: ray batch exceeds 1048576 rays")
	}
	for i, r := range rays {
		if !finiteRayValues(r[:]) || r[3] < 0 || r[7] <= r[3] || (r[4] == 0 && r[5] == 0 && r[6] == 0) {
			return 0, fmt.Errorf("wgpu: invalid ray %d", i)
		}
	}
	return uint32(count), nil
}

func (d *Device) TraceRays(scene *RayScene, rays [][8]float32) (hits [][4]uint32, err error) {
	if d == nil || d.Core() == nil || d.IsReleased() {
		return nil, core.ErrReleased
	}
	if !d.SupportsRayPipeline() {
		return nil, errors.New("wgpu: dedicated ray pipeline unavailable")
	}
	count, err := validateRayBatch(rays)
	if err != nil {
		return nil, err
	}
	tlas, ref, err := scene.binding(d)
	if err != nil {
		return nil, err
	}
	defer d.DispatchPending()
	defer ref.Drop()
	if count == 0 {
		return nil, nil
	}
	defer func() {
		if errors.Is(err, hal.ErrDeviceLost) {
			d.MarkDeviceLost(err.Error())
		}
	}()
	b := raySceneBuild{dev: d.HALDevice(), queue: d.HALQueue().(rayBuildQueueAPI), limit: d.Limits().MaxBufferSize}
	defer b.cleanup()
	input, err := b.upload(hal.RayInputBytes(rays), gputypes.BufferUsageBlasInput)
	if err != nil {
		return nil, err
	}
	size := uint64(count) * hal.RayHitBytes
	out, err := b.buffer(size, gputypes.BufferUsageAccelerationStructureScratch|gputypes.BufferUsageCopySrc)
	if err != nil {
		return nil, err
	}
	readback, err := b.buffer(size, gputypes.BufferUsageMapRead|gputypes.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	enc, err := b.dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{Label: "trace-rays"})
	if err != nil {
		return nil, err
	}
	if err := enc.BeginEncoding("trace-rays"); err != nil {
		enc.DiscardEncoding()
		return nil, err
	}
	release, err := b.dev.(hal.RayPipelineDevice).EncodeRayBatch(enc, hal.RayBatch{
		Scene: tlas, Rays: input, Hits: out, Readback: readback, Count: count, WriteFreshBuffer: b.queue.WriteFreshBuffer,
	})
	if release != nil {
		defer release()
	}
	if err != nil {
		enc.DiscardEncoding()
		return nil, err
	}
	cmd, err := enc.EndEncoding()
	if err != nil {
		enc.DiscardEncoding()
		return nil, err
	}
	defer b.dev.FreeCommandBuffer(cmd)
	if _, err = b.queue.SubmitOffscreen([]hal.CommandBuffer{cmd}); err != nil {
		return nil, fmt.Errorf("%w: trace submission: %w", hal.ErrDeviceLost, err)
	}
	if err := b.dev.WaitIdle(); err != nil {
		return nil, err
	}
	m, err := b.dev.MapBuffer(readback, 0, size)
	if err != nil {
		return nil, err
	}
	hits = m.CopyRayHits(count)
	if err := b.dev.UnmapBuffer(readback); err != nil {
		return nil, err
	}
	return hits, nil
}
