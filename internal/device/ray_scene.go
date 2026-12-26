//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package device

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/resource"
)

// RayGeometry holds opaque triangles in object space. Each consecutive
// triple of vertices is one primitive, in shader primitive_index order.
type RayGeometry struct {
	Vertices [][3]float32
	// VertexBuffer optionally supplies GPU-produced float3 positions at a
	// 16-byte stride instead of Vertices. The storage and BLAS input buffer
	// must have been written on this queue before building. Supply finite
	// positions, and serialize updates and Release with scene creation.
	VertexBuffer             *resource.Buffer
	FirstVertex, VertexCount uint32
}

// RayInstance places one geometry in a ray query scene.
type RayInstance struct {
	Geometry   uint32      // zero-based index into the geometry slice
	Transform  [12]float32 // invertible row-major 3x4 object-to-world transform
	CustomData uint32      // shader instance_custom_data, at most 24 bits
}

// RayScene owns one top-level acceleration structure and an immutable
// bottom-level structure for each geometry. Multiple instances can refer
// to the same geometry. Release the scene before releasing the device.
type RayScene struct {
	placements    rayPlacements
	mu            sync.Mutex
	owner         *Device
	tlas          hal.AccelerationStructure
	instanceCount uint32
	blas          []rayBLAS
	ref           *core.ResourceRef
}

// Release drops the application's reference. Live bind groups continue to
// hold the acceleration structures until the GPU is finished using them.
func (s *RayScene) Release() {
	if s == nil {
		return
	}
	s.mu.Lock()
	ref := s.ref
	s.placements = rayPlacements{}
	s.ref, s.owner, s.tlas, s.blas = nil, nil, nil, nil
	s.mu.Unlock()
	if ref != nil {
		ref.Drop()
	}
}

// binding temporarily pins both levels while a bind group is constructed.
// The caller must drop this reference after acquiring its own or on error.
func (s *RayScene) binding(d *Device) (hal.AccelerationStructure, *core.ResourceRef, error) {
	prev, err := s.snapshot(d)
	return prev.tlas, prev.ref, err
}

// BuildRayScene unwraps the public descriptors without importing the
// public package. The implementation only receives internal handles.
func BuildRayScene[G, I any](d *Device, geometry []G, instances []I, previous *RayScene, reuse, slots []uint32, queries *resource.QuerySet, unwrap func(G) (RayGeometry, error), place func(I) RayInstance) (*RayScene, error) {
	parts := make([]RayGeometry, len(geometry))
	for i, g := range geometry {
		input, err := unwrap(g)
		if err != nil {
			return nil, err
		}
		parts[i] = input
	}
	placements := make([]RayInstance, len(instances))
	for i, v := range instances {
		placements[i] = place(v)
	}
	return d.buildRayScene(parts, placements, previous, reuse, slots, queries)
}

// CreateRayScene builds a ray query scene. Request FeatureRayQuery
// and the adapter's acceleration structure limits when creating the device.
// This operation enqueues the build on the device queue. Subsequent
// submissions on that queue can use the returned scene immediately. Run it
// serially with queue submissions. Input slices can be reused on return.
func (d *Device) CreateRayScene(geometry []RayGeometry, instances []RayInstance) (*RayScene, error) {
	return d.CreateRaySceneCached(geometry, instances, nil, nil)
}

// CreateRaySceneCached builds an immutable scene, optionally sharing
// bottom-level structures with a previous scene on this device. The
// optional reuse slice has one entry per geometry. A zero entry requests a
// fresh build. A nonzero entry is one plus the previous geometry index.
// Leave both vertex sources empty to reuse it, or pass replacement vertices
// to request an update. A nil reuse slice requests all fresh BLAS builds.
// Same-size triangle lists and instance arrays support out-of-place
// refits. Changes in primitive count trigger a fresh build at that level.
//
// Only triangles that need building are uploaded. The previous scene
// remains valid and can be released independently after the call.
func (d *Device) CreateRaySceneCached(geometry []RayGeometry, instances []RayInstance, previous *RayScene, reuse []uint32) (*RayScene, error) {
	return d.buildRayScene(geometry, instances, previous, reuse, nil, nil)
}

func (d *Device) buildRayScene(geometry []RayGeometry, instances []RayInstance, previous *RayScene, reuse, slots []uint32, queries *resource.QuerySet) (*RayScene, error) {
	if d == nil || d.Core() == nil || d.IsReleased() {
		return nil, core.ErrReleased
	}
	if !d.Features().Contains(gputypes.FeatureRayQuery) {
		return nil, errors.New("wgpu: ray scenes require a device with FeatureRayQuery")
	}
	limits := d.Limits()
	queue, ok := d.HALQueue().(rayBuildQueueAPI)
	if !ok {
		return nil, errors.New("wgpu: the backend cannot build ray scenes")
	}
	build := raySceneBuild{
		owner: d, dev: d.HALDevice(), queue: queue,
		destroy: d.DestroyQueue(), limit: limits.MaxBufferSize,
	}
	if build.dev == nil || build.queue == nil || build.destroy == nil {
		return nil, core.ErrReleased
	}
	defer d.DispatchPending()
	defer build.cleanup()
	if queries != nil {
		q := queries.LiveCore()
		if q == nil || q.Ref == nil || queries.Device() != d || !d.Features().Contains(gputypes.FeatureTimestampQuery) {
			return nil, errors.New("wgpu: unavailable ray build timestamps")
		}
		q.Ref.Clone()
		build.inputRefs = append(build.inputRefs, q.Ref)
		build.queries = queries.HALQuerySet()
	}
	if previous != nil {
		snapshot, err := previous.snapshot(d)
		if err != nil {
			return nil, err
		}
		build.previous = snapshot
	}
	if slots != nil {
		var err error
		reuse, err = build.patchPlan(geometry, instances, slots)
		if err != nil {
			return nil, err
		}
	}
	vertexBytes, err := validateRaySceneCached(limits, geometry, instances, len(build.previous.blas), reuse)
	if err != nil {
		return nil, err
	}
	if err := d.flushRayInputs(geometry); err != nil {
		return nil, fmt.Errorf("wgpu: build ray scene: %w", err)
	}
	if err := build.create(geometry, instances, vertexBytes, reuse); err != nil {
		if errors.Is(err, hal.ErrDeviceLost) {
			d.MarkDeviceLost(err.Error())
		}
		return nil, fmt.Errorf("wgpu: build ray scene: %w", err)
	}
	return build.finish(d), nil
}

// flushRayInputs submits what Queue.WriteBuffer holds back for the next
// submission. The build goes past it, and would read the vertices from before
// the write.
func (d *Device) flushRayInputs(geometry []RayGeometry) error {
	for i := range geometry {
		if geometry[i].VertexBuffer == nil {
			continue
		}
		if pending := d.queue.Pending(); pending != nil && pending.HasPendingWork() {
			_, err := d.queue.Submit(nil)
			return err
		}
		return nil
	}
	return nil
}

// maxRayInstanceStride is the size of the largest instance record: 72 bytes on
// Metal (MTLIndirectAccelerationStructureInstanceDescriptor), 64 on Vulkan and
// DirectX 12.
const maxRayInstanceStride = 72

// The queue operations of a scene build. CPU uploads use fresh buffers. Previously
// submitted GPU inputs are synchronized separately by the build.
type rayBuildQueueAPI interface {
	PollCompleted() uint64
	SubmitOffscreen([]hal.CommandBuffer) (uint64, error)
	WriteFreshBuffer(hal.Buffer, uint64, []byte) error
}

func validateRayScene(limits gputypes.Limits, geometry []RayGeometry, instances []RayInstance) (int, error) {
	return validateRaySceneCached(limits, geometry, instances, 0, nil)
}

func validateRaySceneCached(limits gputypes.Limits, geometry []RayGeometry, instances []RayInstance, previousCount int, reuse []uint32) (int, error) {
	if reuse != nil && len(reuse) != len(geometry) {
		return 0, errors.New("wgpu: expected one ray reuse entry per geometry")
	}
	if len(geometry) == 0 || limits.MaxBlasGeometryCount == 0 {
		return 0, errors.New("wgpu: ray scene requires triangle geometry and enabled BLAS limits")
	}
	maxBytes := min(limits.MaxBufferSize, uint64(math.MaxInt))
	if len(instances) == 0 || uint64(len(instances)) > uint64(limits.MaxTlasInstanceCount) || uint64(len(instances)) > maxBytes/maxRayInstanceStride {
		return 0, fmt.Errorf("wgpu: invalid ray instance count %d", len(instances))
	}
	var count uint64
	for i, g := range geometry {
		if i < len(reuse) && reuse[i] != 0 {
			if int64(reuse[i]) > int64(previousCount) {
				return 0, fmt.Errorf("wgpu: unknown previous geometry %d for ray geometry %d", reuse[i]-1, i)
			}
			if len(g.Vertices) == 0 && g.VertexBuffer == nil && g.VertexCount == 0 && g.FirstVertex == 0 {
				continue
			}
		}
		n, err := validateRayGeometry(limits, g, i)
		if err != nil {
			return 0, err
		}
		count += n
		if count > math.MaxUint32 || count > maxBytes/12 {
			return 0, errors.New("wgpu: ray scene vertex upload exceeds device limits")
		}
	}
	for i, in := range instances {
		if uint64(in.Geometry) >= uint64(len(geometry)) || in.CustomData >= 1<<24 {
			return 0, fmt.Errorf("wgpu: invalid geometry or 24-bit custom data in ray instance %d", i)
		}
		m := in.Transform
		if !finiteRayValues(m[:]) || !invertibleRayTransform(m) {
			return 0, fmt.Errorf("wgpu: invalid transform in ray instance %d", i)
		}
	}
	return int(count) * 12, nil
}

// validateRayGeometry returns the number of CPU vertices to upload.
func validateRayGeometry(limits gputypes.Limits, g RayGeometry, i int) (uint64, error) {
	if g.VertexBuffer != nil {
		if len(g.Vertices) != 0 || g.VertexCount == 0 || g.VertexCount%3 != 0 || g.VertexCount/3 > limits.MaxBlasPrimitiveCount {
			return 0, fmt.Errorf("wgpu: invalid buffered geometry %d", i)
		}
		if g.VertexBuffer.CoreBuffer() == nil || g.VertexBuffer.IsReleased() {
			return 0, core.ErrReleased
		}
		if (uint64(g.FirstVertex)+uint64(g.VertexCount))*16 > g.VertexBuffer.Size() {
			return 0, fmt.Errorf("wgpu: ray input exceeds buffer size at geometry %d", i)
		}
		return 0, nil
	}
	if g.FirstVertex != 0 || g.VertexCount != 0 {
		return 0, fmt.Errorf("wgpu: missing ray input buffer for geometry %d", i)
	}
	n := uint64(len(g.Vertices))
	if n == 0 || n%3 != 0 || n/3 > uint64(limits.MaxBlasPrimitiveCount) {
		return 0, fmt.Errorf("wgpu: invalid vertex count %d for ray geometry %d", n, i)
	}
	for _, p := range g.Vertices {
		if !finiteRayValues(p[:]) {
			return 0, fmt.Errorf("wgpu: nonfinite position in ray geometry %d", i)
		}
	}
	return n, nil
}

func finiteRayValues(values []float32) bool {
	for _, v := range values {
		if !(v >= -math.MaxFloat32 && v <= math.MaxFloat32) {
			return false
		}
	}
	return true
}

func invertibleRayTransform(m [12]float32) bool {
	a, b, c := float64(m[0]), float64(m[1]), float64(m[2])
	d, e, f := float64(m[4]), float64(m[5]), float64(m[6])
	g, h, i := float64(m[8]), float64(m[9]), float64(m[10])
	return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g) != 0
}

// A build owns every partially allocated resource until construction and
// submission succeed. Only the placement buffer survives with the new scene.
type raySceneBuild struct {
	queries       hal.QuerySet
	placements    rayPlacements
	patch         rayPatch
	owner         *Device
	inputRefs     []*core.ResourceRef
	inputs        []hal.BufferBarrier
	dev           hal.Device
	queue         rayBuildQueueAPI
	destroy       *core.DestroyQueue
	limit         uint64
	previous      raySceneSnapshot
	blas          []rayBLAS
	instanceCount uint32
	buffers       []hal.Buffer
	structures    []hal.AccelerationStructure
	builds        []hal.BuildAccelerationStructureDescriptor
	submission    uint64
	cmd           hal.CommandBuffer
}

func (b *raySceneBuild) cleanup() {
	releaseRayStructures(b.dev, b.structures)
	if b.placements.buffer != nil {
		b.dev.DestroyBuffer(b.placements.buffer)
		b.placements.buffer = nil
	}
	for _, ref := range b.inputRefs {
		ref.Drop()
	}
	if b.previous.ref != nil {
		b.previous.ref.Drop()
	}
	for _, buffer := range b.buffers {
		b.dev.DestroyBuffer(buffer)
	}
}

func releaseRayStructures(dev hal.Device, structures []hal.AccelerationStructure) {
	// The final element is the TLAS which references all earlier BLASes.
	for i := len(structures) - 1; i >= 0; i-- {
		dev.DestroyAccelerationStructure(structures[i])
	}
}

func (b *raySceneBuild) buffer(size uint64, usage gputypes.BufferUsage) (hal.Buffer, error) {
	if size == 0 || size > b.limit {
		return nil, fmt.Errorf("invalid ray build buffer size %d", size)
	}
	buf, err := b.dev.CreateBuffer(&hal.BufferDescriptor{Label: "ray-build", Size: size, Usage: usage})
	if err != nil {
		return nil, err
	}
	b.buffers = append(b.buffers, buf)
	return buf, nil
}

func (b *raySceneBuild) upload(data []byte, usage gputypes.BufferUsage) (hal.Buffer, error) {
	buf, err := b.buffer(uint64(len(data)), usage|gputypes.BufferUsageMapWrite)
	if err != nil {
		return nil, err
	}
	if err := b.queue.WriteFreshBuffer(buf, 0, data); err != nil {
		return nil, err
	}
	return buf, nil
}

func (b *raySceneBuild) add(entries *hal.AccelerationStructureEntries, format hal.AccelerationStructureFormat, source hal.AccelerationStructure) error {
	flags := gputypes.ASFlagPreferFastTrace | gputypes.ASFlagAllowUpdate
	sizes := b.dev.GetAccelerationStructureBuildSizes(&hal.GetAccelerationStructureBuildSizesDescriptor{Entries: entries, Flags: flags})
	if sizes.AccelerationStructureSize == 0 {
		return errors.New("device returned no acceleration structure size")
	}
	structure, err := b.dev.CreateAccelerationStructure(&hal.AccelerationStructureDescriptor{Label: "ray-scene", Size: sizes.AccelerationStructureSize, Format: format})
	if err != nil {
		return err
	}
	b.structures = append(b.structures, structure)
	// Separate buffers let the HAL align each scratch allocation for the
	// adapter. Parallel builds must never alias each other's scratch.
	mode, scratchBytes := hal.AccelerationStructureBuildModeBuild, sizes.BuildScratchSize
	if source != nil {
		mode, scratchBytes = hal.AccelerationStructureBuildModeUpdate, sizes.UpdateScratchSize
	}
	scratch, err := b.buffer(max(1, scratchBytes), gputypes.BufferUsageAccelerationStructureScratch)
	if err != nil {
		return err
	}
	b.builds = append(b.builds, hal.BuildAccelerationStructureDescriptor{
		Entries: entries, Mode: mode, Flags: flags, SourceAccelerationStructure: source,
		DestinationAccelerationStructure: structure, ScratchBuffer: scratch,
	})
	return nil
}

// vertexInput borrows the buffer through the build fence. The public
// tracker still sees storage usage, so restore it after the BLAS build.
func (b *raySceneBuild) vertexInput(v *resource.Buffer) (hal.Buffer, error) {
	buf := v.CoreBuffer()
	const required = gputypes.BufferUsageStorage | gputypes.BufferUsageBlasInput
	if buf == nil || buf.Device() != b.owner.Core() || v.Usage()&required != required || v.MapState() != resource.MapStateUnmapped {
		return nil, errors.New("invalid ray vertex input buffer")
	}
	raw := v.HALBuffer()
	if raw == nil || buf.Ref == nil {
		return nil, core.ErrReleased
	}
	for _, ref := range b.inputRefs {
		if ref == buf.Ref {
			return raw, nil
		}
	}
	buf.Ref.Clone()
	b.inputRefs = append(b.inputRefs, buf.Ref)
	b.inputs = append(b.inputs, hal.BufferBarrier{Buffer: raw, Usage: hal.BufferUsageTransition{
		OldUsage: gputypes.BufferUsageStorage | gputypes.BufferUsageCopyDst, NewUsage: gputypes.BufferUsageBlasInput,
	}})
	return raw, nil
}

func packRayVertices(geometry []RayGeometry, vertexBytes int) []byte {
	data := make([]byte, 0, vertexBytes)
	for _, g := range geometry {
		for _, p := range g.Vertices {
			for _, v := range p {
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
			}
		}
	}
	return data
}

func (b *raySceneBuild) create(geometry []RayGeometry, instances []RayInstance, vertexBytes int, reuse []uint32) error {
	data := packRayVertices(geometry, vertexBytes)
	var vertices hal.Buffer
	if len(data) != 0 {
		var err error
		vertices, err = b.upload(data, gputypes.BufferUsageBlasInput)
		if err != nil {
			return err
		}
	}
	b.blas = make([]rayBLAS, len(geometry))
	b.instanceCount = uint32(len(instances)) //nolint:gosec // G115: validated against MaxTlasInstanceCount
	var first uint32
	for i, g := range geometry {
		n := uint32(len(g.Vertices)) //nolint:gosec // G115: total CPU vertex count checked against MaxUint32
		input, base, stride := vertices, first, uint64(12)
		if g.VertexBuffer != nil {
			var err error
			input, err = b.vertexInput(g.VertexBuffer)
			if err != nil {
				return err
			}
			base, n, stride = g.FirstVertex, g.VertexCount, 16
		} else if n == 0 {
			b.blas[i] = b.previous.blas[reuse[i]-1]
			continue
		}
		entries := &hal.AccelerationStructureEntries{Triangles: []hal.AccelerationStructureTriangles{{
			VertexBuffer: input, VertexFormat: gputypes.VertexFormatFloat32x3, FirstVertex: base, VertexCount: n, VertexStride: stride, Flags: gputypes.ASGeometryFlagOpaque,
		}}}
		// All BLASes use a single non-indexed, opaque float3 triangle
		// list. Equal vertex counts therefore preserve the build layout.
		var source hal.AccelerationStructure
		if i < len(reuse) && reuse[i] != 0 {
			if old := b.previous.blas[reuse[i]-1]; old.vertexCount == n {
				source = old.as
			}
		}
		if err := b.add(entries, hal.AccelerationStructureFormatBottomLevel, source); err != nil {
			return err
		}
		as := b.structures[len(b.structures)-1]
		b.blas[i] = rayBLAS{as: as, address: b.dev.GetAccelerationStructureDeviceAddress(as), vertexCount: n}
		if b.blas[i].address == 0 {
			return errors.New("missing BLAS device address")
		}
		if g.VertexBuffer == nil {
			first += n
		}
	}
	data = data[:0]
	if cap(data) < len(instances)*maxRayInstanceStride {
		data = make([]byte, 0, len(instances)*maxRayInstanceStride)
	}
	for _, in := range instances {
		data = append(data, b.dev.TlasInstanceToBytes(hal.TlasInstance{Transform: in.Transform, CustomData: in.CustomData, Mask: 0xff, BlasAddress: b.blas[in.Geometry].address})...)
	}
	if len(data) == 0 || len(data) > len(instances)*maxRayInstanceStride || len(data)%len(instances) != 0 {
		return errors.New("invalid instance encoding")
	}
	b.patch.stride = uint64(len(data) / len(instances))
	records, err := b.placementBuffer(data, geometry, instances)
	if err != nil {
		return err
	}
	parts := make([]hal.AccelerationStructure, len(b.blas))
	for i := range b.blas {
		parts[i] = b.blas[i].as
	}
	entries := &hal.AccelerationStructureEntries{Instances: &hal.AccelerationStructureInstances{Buffer: records, Count: b.instanceCount, Structures: parts}}
	var source hal.AccelerationStructure
	if b.previous.instanceCount == b.instanceCount {
		source = b.previous.tlas
	}
	if err := b.add(entries, hal.AccelerationStructureFormatTopLevel, source); err != nil {
		return err
	}
	return b.submit()
}

// Keep the markers inside the offscreen build command buffer so time
// spent on CPU submission or waiting for readback never enters the pair.
func (b *raySceneBuild) stamp(enc hal.CommandEncoder, index uint32) {
	if b.queries == nil {
		return
	}
	pass := enc.BeginComputePass(&hal.ComputePassDescriptor{TimestampWrites: &hal.ComputePassTimestampWrites{
		QuerySet: b.queries, BeginningOfPassWriteIndex: &index,
	}})
	pass.End()
}

func (b *raySceneBuild) submit() error {
	enc, err := b.dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{Label: "ray-scene"})
	if err != nil {
		return err
	}
	if err = enc.BeginEncoding("ray-scene"); err != nil {
		enc.DiscardEncoding()
		return err
	}
	b.encodePatch(enc)
	b.stamp(enc, 0)
	last := len(b.builds) - 1
	if last != 0 {
		if b.previous.ref != nil {
			// An earlier submission may have just built the refit source.
			enc.PlaceAccelerationStructureBarrier(hal.AccelerationStructureBarrier{Usage: hal.AccelerationStructureUsageTransition{
				OldUsage: hal.AccelerationStructureUsesBuildOutput, NewUsage: hal.AccelerationStructureUsesBuildInput,
			}})
		}
		if len(b.inputs) != 0 {
			enc.TransitionBuffers(b.inputs)
		}
		enc.BuildAccelerationStructures(b.builds[:last])
		if len(b.inputs) != 0 {
			for i := range b.inputs {
				u := &b.inputs[i].Usage
				u.OldUsage, u.NewUsage = u.NewUsage, u.OldUsage
			}
			enc.TransitionBuffers(b.inputs)
		}
	}
	enc.PlaceAccelerationStructureBarrier(hal.AccelerationStructureBarrier{Usage: hal.AccelerationStructureUsageTransition{
		OldUsage: hal.AccelerationStructureUsesBuildOutput, NewUsage: hal.AccelerationStructureUsesBuildInput,
	}})
	b.stamp(enc, 1)
	b.stamp(enc, 2)
	enc.BuildAccelerationStructures(b.builds[last:])
	enc.PlaceAccelerationStructureBarrier(hal.AccelerationStructureBarrier{Usage: hal.AccelerationStructureUsageTransition{
		OldUsage: hal.AccelerationStructureUsesBuildOutput, NewUsage: hal.AccelerationStructureUsesShaderInput,
	}})
	b.stamp(enc, 3)
	cmd, err := enc.EndEncoding()
	if err != nil {
		enc.DiscardEncoding()
		return err
	}
	// Building an offscreen structure cannot consume the next image's
	// acquire semaphore or signal its present semaphore.
	idx, err := b.queue.SubmitOffscreen([]hal.CommandBuffer{cmd})
	if err != nil {
		b.dev.FreeCommandBuffer(cmd)
		// The driver may already have advanced the queue's relay and
		// fence. A follow-up submission could wait on an unsignaled relay.
		return fmt.Errorf("%w: ray build submission failed: %w", hal.ErrDeviceLost, err)
	}
	b.submission, b.cmd = idx, cmd
	return nil
}
