// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package software

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/software/raster"
	"github.com/trogonengine/gpu/internal/hal/software/shader"
)

// vertexStage is the vertex entry point of the current pipeline with its
// interface resolved for one draw: the builtins, every @location input with
// the vertex buffer bytes its attribute reads, and the @location outputs.
type vertexStage struct {
	parsed *shader.Module
	entry  string

	vertexIndexVar, instanceIndexVar, positionVar uint32
	hasVertexIndex, hasInstanceIndex              bool

	inputs  []vertexInput
	outputs []locationVar // in interface order
}

type locationVar struct {
	varID    uint32
	location int
}

// vertexInput is a @location input fed from a vertex buffer: element i of
// the buffer starts at offset + i*stride of data. The buffer is the one
// bound to the slot of the layout that declares the attribute, whichever
// slot that is; slots the pipeline does not use are never read.
type vertexInput struct {
	varID       uint32
	data        []byte
	offset      uint64 // the binding's offset plus the attribute's
	stride      uint64 // 0 is WebGPU's broadcast: every vertex reads element 0
	perInstance bool
	format      gputypes.VertexFormat
}

// newVertexStage resolves the vertex stage of the current pipeline against
// the bound vertex buffers. It returns nil when the pipeline has no
// interpretable vertex entry point with a position output.
func (r *RenderPassEncoder) newVertexStage() *vertexStage {
	if r.pipeline == nil || r.pipeline.desc == nil || r.pipeline.vertex == nil {
		return nil
	}
	parsed := r.pipeline.vertex
	vs := &vertexStage{parsed: parsed, entry: r.pipeline.desc.Vertex.EntryPoint}
	ep, ok := parsed.EntryPoints[vs.entry]
	if !ok || ep.ExecutionModel != shader.ExecutionModelVertex {
		return nil
	}
	layouts := r.pipeline.desc.Vertex.Buffers
	hasPosition := false
	for _, varID := range ep.InterfaceIDs {
		vi, exists := parsed.Variables[varID]
		if !exists {
			continue
		}
		builtIn := parsed.GetBuiltIn(varID)
		loc := parsed.GetLocation(varID)
		switch {
		case vi.StorageClass == shader.StorageClassInput && builtIn == shader.BuiltInVertexIndex:
			vs.vertexIndexVar, vs.hasVertexIndex = varID, true
		case vi.StorageClass == shader.StorageClassInput && builtIn == shader.BuiltInInstanceIndex:
			vs.instanceIndexVar, vs.hasInstanceIndex = varID, true
		case vi.StorageClass == shader.StorageClassOutput && builtIn == shader.BuiltInPosition:
			vs.positionVar, hasPosition = varID, true
		case vi.StorageClass == shader.StorageClassInput && loc >= 0:
			if in, ok := r.vertexInputOf(layouts, varID, loc); ok {
				vs.inputs = append(vs.inputs, in)
			}
		case vi.StorageClass == shader.StorageClassOutput && loc >= 0:
			vs.outputs = append(vs.outputs, locationVar{varID: varID, location: loc})
		}
	}
	if !hasPosition {
		return nil
	}
	return vs
}

// vertexInputOf finds the attribute of shader location loc in layouts and
// the buffer bound to its slot. ok is false when no layout declares the
// location or nothing is bound to the slot; the input then keeps the
// interpreter's default.
func (r *RenderPassEncoder) vertexInputOf(layouts []gputypes.VertexBufferLayout, varID uint32, loc int) (vertexInput, bool) {
	for slot := range layouts {
		layout := &layouts[slot]
		for _, attr := range layout.Attributes {
			if int(attr.ShaderLocation) != loc {
				continue
			}
			if slot >= len(r.vertexBufs) || r.vertexBufs[slot].buffer == nil {
				return vertexInput{}, false
			}
			vb := r.vertexBufs[slot]
			vb.buffer.mu.RLock()
			data := vb.buffer.data
			vb.buffer.mu.RUnlock()
			return vertexInput{
				varID:       varID,
				data:        data,
				offset:      vb.offset + attr.Offset,
				stride:      layout.ArrayStride,
				perInstance: layout.StepMode == gputypes.VertexStepModeInstance,
				format:      attr.Format,
			}, true
		}
	}
	return vertexInput{}, false
}

// varyingSlot is one fragment @location input in the interpolated
// attributes: the vertex output that feeds it and the lanes it takes.
type varyingSlot struct {
	outVar uint32
	fed    bool // a vertex output has the location
	width  int
}

// varyingLayout is the order of the interpolated attributes of a draw: the
// fragment stage's @location inputs by ascending location
// (fragmentInterfaceOf), each fed by the vertex output of the same
// location. Vertex outputs the fragment stage does not read are dropped.
// Without a fragment stage the attributes are every vertex output in
// interface order, padded to four lanes, which the interpolated color path
// reads as RGBA.
type varyingLayout struct {
	slots       []varyingSlot
	lanes       int
	noFragment  bool
	passthrough []locationVar
}

func (r *RenderPassEncoder) newVaryingLayout(vs *vertexStage) varyingLayout {
	fi, ok := r.fragmentInterfaceOf()
	if !ok {
		return varyingLayout{noFragment: true, passthrough: vs.outputs}
	}
	var vl varyingLayout
	for _, li := range fi.locationInputs {
		slot := varyingSlot{width: li.width}
		for _, out := range vs.outputs {
			if out.location == li.location {
				slot.outVar, slot.fed = out.varID, true
				break
			}
		}
		vl.slots = append(vl.slots, slot)
		vl.lanes += slot.width
	}
	return vl
}

// attributes returns the interpolated attributes of a vertex from the
// vertex stage's outputs.
func (vl *varyingLayout) attributes(outputs map[uint32]shader.Value) []float32 {
	if vl.noFragment {
		if len(vl.passthrough) == 0 {
			return nil
		}
		var attrs []float32
		for _, lo := range vl.passthrough {
			if v, ok := outputs[lo.varID]; ok {
				attrs = shader.AppendInterfaceLanes(attrs, v)
			}
		}
		for len(attrs) < 4 {
			attrs = append(attrs, 1.0)
		}
		return attrs
	}
	if vl.lanes == 0 {
		return nil
	}
	attrs := make([]float32, 0, vl.lanes)
	for _, slot := range vl.slots {
		end := len(attrs) + slot.width
		if v, ok := outputs[slot.outVar]; ok && slot.fed {
			attrs = shader.AppendInterfaceLanes(attrs, v)
		}
		// The slot is exactly its input's width: a missing or narrower
		// output leaves zeros, a wider one is cut.
		for len(attrs) < end {
			attrs = append(attrs, 0)
		}
		attrs = attrs[:end]
	}
	return attrs
}

// vertexShadeWorkers returns the most goroutines the vertex stage of a draw
// runs on, and minWorkerVertices is the fewest vertices worth a goroutine
// of their own: draws of fewer than twice as many vertices stay serial.
// Tests change both.
var (
	vertexShadeWorkers = func() int { return runtime.GOMAXPROCS(0) }
	minWorkerVertices  = uint64(128)
)

// shadeWorkers returns how many goroutines shade total vertices of the
// vertex stage vs: at most vertexShadeWorkers, one per minWorkerVertices
// vertices, and 1 for an entry point that may write memory other
// invocations see (WGSL vertex shaders cannot; a SPIR-V module might).
func shadeWorkers(vs *vertexStage, total uint64) int {
	n := uint64(vertexShadeWorkers())
	if minWorkerVertices > 0 {
		n = min(n, total/minWorkerVertices)
	}
	if n <= 1 || vs.parsed.WritesSharedMemory(vs.entry) {
		return 1
	}
	return int(n)
}

// shadeVertex runs the vertex shader of vs for vertex vertexID of instance
// instanceID with context ctx and maps inputs and outputs, which it reuses:
// a caller shading vertices concurrently gives each goroutine its own
// context (ExecutionContext.Fork) and maps. ok is false when the shader
// fails, with its error, or writes no position.
func shadeVertex(
	vs *vertexStage, vl *varyingLayout, ctx *shader.ExecutionContext, inputs, outputs map[uint32]shader.Value,
	vertexID, instanceID uint32,
) (v raster.ClipSpaceVertex, ok bool, err error) {
	clear(inputs)
	if vs.hasVertexIndex {
		inputs[vs.vertexIndexVar] = shader.ValUint(vertexID)
	}
	if vs.hasInstanceIndex {
		inputs[vs.instanceIndexVar] = shader.ValUint(instanceID)
	}
	for i := range vs.inputs {
		in := &vs.inputs[i]
		idx := vertexID
		if in.perInstance {
			idx = instanceID
		}
		vals := readVertexAttribute(in.data, in.offset+uint64(idx)*in.stride, in.format)
		if vals == nil {
			continue
		}
		// A shader input wider than its format takes the
		// components the format lacks from (0, 0, 0, 1), as
		// WebGPU's vertex processing fills them.
		if len(vals) < 4 {
			fill := [4]float32{0, 0, 0, 1}
			if _, ok := intVertexFormats[in.format]; ok {
				fill[3] = math.Float32frombits(1)
			}
			copy(fill[:], vals)
			vals = fill[:]
		}
		// Converted by the input variable's type: an integer
		// attribute's lanes are its words' bits.
		inputs[in.varID] = vs.parsed.InterfaceValue(in.varID, vals)
	}

	ctx.Inputs = inputs
	if err := vs.parsed.ExecuteInto(vs.entry, ctx, outputs); err != nil {
		return raster.ClipSpaceVertex{}, false, err
	}
	posVal, posOK := outputs[vs.positionVar]
	if !posOK {
		return raster.ClipSpaceVertex{}, false, nil
	}
	return raster.ClipSpaceVertex{
		Position:   shader.Vec4ToFloat32(posVal),
		Attributes: vl.attributes(outputs),
	}, true, nil
}

// shadeVertices runs the vertex stage for every vertex of every instance of
// a draw and assembles the primitives. ok is false when the shader fails.
// A draw of enough vertices is shaded on several goroutines
// (shadeVerticesParallel); primitives are assembled in draw order either
// way.
func (r *RenderPassEncoder) shadeVertices(
	vs *vertexStage, asm *primitiveAssembler, vl *varyingLayout,
	vertexCount, instanceCount, firstVertex, firstInstance uint32,
) (triangles []raster.Triangle, ok bool) {
	ctx := r.buildExecutionContext()
	if workers := shadeWorkers(vs, uint64(vertexCount)*uint64(instanceCount)); workers > 1 {
		return r.shadeVerticesParallel(vs, asm, *vl, ctx, workers, vertexCount, instanceCount, firstVertex, firstInstance)
	}
	// Each vertex consumes the previous invocation's maps before reuse.
	inputs := make(map[uint32]shader.Value, len(vs.inputs)+2)
	outputs := make(map[uint32]shader.Value, len(vs.outputs)+1)
	for inst := range instanceCount {
		instanceID := firstInstance + inst
		vertices := make([]raster.ClipSpaceVertex, 0, vertexCount)
		for vert := range vertexCount {
			if r.isRestart(vert) {
				// Primitive restart: the strip ends here and a new one
				// starts at the next index.
				triangles = asm.assemble(triangles, vertices)
				vertices = vertices[:0]
				continue
			}
			vertexID := r.drawVertexIndex(firstVertex, vert)
			v, ok, err := shadeVertex(vs, vl, ctx, inputs, outputs, vertexID, instanceID)
			if !ok {
				logVertexFailure(vertexID, instanceID, err)
				return nil, false
			}
			vertices = append(vertices, v)
		}
		triangles = asm.assemble(triangles, vertices)
	}
	return triangles, true
}

// shadeVerticesParallel is shadeVertices on workers goroutines. The draw's
// vertices, instance after instance, are cut into workers contiguous bands;
// each goroutine shades its band with a fork of ctx and maps of its own,
// into its slots of one slice. Vertex invocations are independent (the
// entry point writes no memory other invocations see, shadeWorkers), so
// the vertices are those the serial loop computes. After a vertex fails, no
// goroutine shades a vertex after it, and the draw reports the first
// failing vertex in draw order, as the serial loop does. The primitives are
// then assembled serially, in draw order, restarts included. vl is a copy,
// so only this path moves it to the heap for its goroutines.
func (r *RenderPassEncoder) shadeVerticesParallel(
	vs *vertexStage, asm *primitiveAssembler, vl varyingLayout, ctx *shader.ExecutionContext,
	workers int, vertexCount, instanceCount, firstVertex, firstInstance uint32,
) (triangles []raster.Triangle, ok bool) {
	total := uint64(vertexCount) * uint64(instanceCount)
	shaded := make([]raster.ClipSpaceVertex, total)
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
		failed   atomic.Uint64 // the first failing position, total if none
	)
	failed.Store(total)
	for w := range uint64(workers) {
		lo, hi := total*w/uint64(workers), total*(w+1)/uint64(workers)
		wctx := ctx.Fork()
		wg.Go(func() {
			inputs := make(map[uint32]shader.Value, len(vs.inputs)+2)
			outputs := make(map[uint32]shader.Value, len(vs.outputs)+1)
			for i := lo; i < hi && i < failed.Load(); i++ {
				inst, vert := uint32(i/uint64(vertexCount)), uint32(i%uint64(vertexCount))
				if r.isRestart(vert) {
					continue
				}
				v, ok, err := shadeVertex(vs, &vl, wctx, inputs, outputs, r.drawVertexIndex(firstVertex, vert), firstInstance+inst)
				if !ok {
					mu.Lock()
					if i < failed.Load() {
						failed.Store(i)
						firstErr = err
					}
					mu.Unlock()
					return
				}
				shaded[i] = v
			}
		})
	}
	wg.Wait()
	if i := failed.Load(); i < total {
		logVertexFailure(r.drawVertexIndex(firstVertex, uint32(i%uint64(vertexCount))), firstInstance+uint32(i/uint64(vertexCount)), firstErr)
		return nil, false
	}

	for inst := range uint64(instanceCount) {
		vertices := shaded[inst*uint64(vertexCount) : (inst+1)*uint64(vertexCount)]
		start := 0
		for vert := range vertexCount {
			if r.isRestart(vert) {
				triangles = asm.assemble(triangles, vertices[start:vert])
				start = int(vert) + 1
			}
		}
		triangles = asm.assemble(triangles, vertices[start:])
	}
	return triangles, true
}

// logVertexFailure logs a vertex shader error; a vertex without a position
// output (err nil) fails silently.
func logVertexFailure(vertexID, instanceID uint32, err error) {
	if err != nil {
		hal.Logger().Debug("software: vertex shader failed",
			"vertex", vertexID, "instance", instanceID, "error", err)
	}
}

// executeShaderDraw draws with the pipeline's vertex stage: vertex fetch
// from the buffers its layouts name, the vertex shader per vertex,
// primitive assembly and the fragment stage. It reports false when the
// pipeline has no vertex stage it can run.
func (r *RenderPassEncoder) executeShaderDraw(w, h int, vertexCount, instanceCount, firstVertex, firstInstance uint32) bool {
	vs := r.newVertexStage()
	if vs == nil {
		return false
	}
	if !r.cleared {
		r.applyClear()
	}

	pipe := r.rasterPipeline(w, h)
	r.configureRasterPipeline(pipe)
	targets := r.routeColorOutput(pipe)

	vl := r.newVaryingLayout(vs)
	asm := r.newPrimitiveAssembler(w, h, r.interpolationMasks())
	triangles, ok := r.shadeVertices(vs, &asm, &vl, vertexCount, instanceCount, firstVertex, firstInstance)
	if !ok {
		return false
	}

	// A shader with derivatives or implicit-LOD samples runs in quads.
	if r.drawQuads(pipe, triangles, targets) {
		return true
	}

	// Several color attachments: every @location output goes to its target.
	if r.hasMRT() {
		if mrtFunc, mayDiscard := r.buildMRTFragmentShaderFunc(); mrtFunc != nil {
			pipe.DrawTrianglesWithMRTShader(triangles, mrtFunc, writeMRTLocations(targets), mayDiscard)
			return true
		}
	}

	// A fragment shader that reads any per-fragment input (an interpolated
	// @location or a builtin such as the position) runs per pixel; one that
	// reads none gives the same result everywhere and runs once.
	switch fragFunc, mayDiscard := r.buildFragmentShaderFunc(); {
	case fragFunc != nil:
		pipe.DrawTrianglesWithFragmentShader(triangles, fragFunc, mayDiscard)
	case len(vs.outputs) > 0 && r.pipeline.fragment == nil:
		pipe.DrawTrianglesInterpolated(triangles)
	default:
		color, discard := r.executeSPIRVFragment()
		if discard {
			return true
		}
		samples := r.alphaToCoverageSamples()
		if samples == 0 {
			pipe.DrawTriangles(triangles, color)
			return true
		}
		keep := alphaCoverage(color[3], samples)
		pipe.DrawTrianglesWithFragmentShader(triangles, func(frag *raster.Fragment) ([4]float32, bool) {
			frag.Coverage &= keep
			return color, frag.Coverage == 0
		}, true)
	}
	return true
}

// alphaToCoverageSamples returns the pipeline's sample count when it
// enables alpha to coverage, 0 otherwise.
func (r *RenderPassEncoder) alphaToCoverageSamples() int {
	if r.pipeline == nil || r.pipeline.desc == nil || !r.pipeline.desc.Multisample.AlphaToCoverageEnabled {
		return 0
	}
	return max(int(r.pipeline.desc.Multisample.Count), 1)
}

// alphaCoverage is the alpha-to-coverage mask of a fragment whose location
// 0 alpha is alpha, for a pixel of the given sample count: the number of
// samples nearest to alpha*samples, none at alpha 0 and all at alpha 1.
// WebGPU leaves which samples to the implementation; these are the lowest.
func alphaCoverage(alpha float32, samples int) uint8 {
	if !(alpha > 0) { // also NaN
		return 0
	}
	n := min(int(alpha*float32(samples)+0.5), samples)
	return uint8(1)<<n - 1
}
