//go:build !(js && wasm)

package encoder

import (
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/pipeline"
)

// pcTestLayout is the HAL pipeline layout double of the push constant tests.
type pcTestLayout struct{}

func (pcTestLayout) Destroy() {}

// pcTestPass records push constant uploads next to the bundle test pass's
// commands.
type pcTestPass struct {
	*bundleTestRenderPass
}

func (p pcTestPass) SetPushConstants(_ hal.PipelineLayout, stages gputypes.ShaderStages, offset uint32, data []byte) {
	p.calls = append(p.calls, fmt.Sprintf("SetPushConstants(%d, %d, %v)", stages, offset, data))
}

type pcTestCommandEncoder struct {
	bundleTestCommandEncoder
}

func (e *pcTestCommandEncoder) BeginRenderPass(*hal.RenderPassDescriptor) hal.RenderPassEncoder {
	return pcTestPass{e.pass}
}

type pcTestHALDevice struct {
	testHALDevice
	commandEncoder *pcTestCommandEncoder
}

func (d pcTestHALDevice) CreateCommandEncoder(*hal.CommandEncoderDescriptor) (hal.CommandEncoder, error) {
	return d.commandEncoder, nil
}

// newPushConstantRig is newBundleTestRig on a device with
// FeaturePushConstants, whose backend pass records push constants.
func newPushConstantRig(t *testing.T, features gputypes.Features) *bundleTestRig {
	t.Helper()
	command := &pcTestCommandEncoder{bundleTestCommandEncoder{pass: &bundleTestRenderPass{}}}
	raw := pcTestHALDevice{commandEncoder: command}
	limits := gputypes.DefaultLimits()
	limits.MaxComputeWorkgroupsPerDimension = 0
	limits.MaxPushConstantSize = 128
	device := core.NewDevice(raw, nil, features, limits, "push-constant-test")
	t.Cleanup(device.Destroy)
	return &bundleTestRig{device: device, view: testDeviceView{device: device, raw: raw}, pass: command.pass}
}

// pcPipeline returns a pipeline whose layout has ranges.
func pcPipeline(r *bundleTestRig, layout *core.PushConstantLayout) *pipeline.RenderPipeline {
	return r.pipelineInit(&pipeline.RenderPipelineInit{
		PassContext:   core.RenderPassContext{ColorFormats: rgba8Formats, SampleCount: 1},
		PushConstants: layout,
	})
}

func pcRanges() *core.PushConstantLayout {
	return core.NewPushConstantLayout(pcTestLayout{}, []hal.PushConstantRange{
		{Stages: gputypes.ShaderStageVertex, Range: hal.Range{Start: 0, End: 8}},
		{Stages: gputypes.ShaderStageFragment, Range: hal.Range{Start: 8, End: 16}},
	})
}

const (
	pcVertex   = gputypes.ShaderStageVertex
	pcFragment = gputypes.ShaderStageFragment
)

func TestRenderPassSetPushConstants(t *testing.T) {
	rig := newPushConstantRig(t, gputypes.Features(gputypes.FeaturePushConstants))
	layout := pcRanges()
	first, second := pcPipeline(rig, layout), pcPipeline(rig, layout)
	other := pcPipeline(rig, pcRanges())

	encoder, pass := rig.beginPass(t, false)
	pass.SetPipeline(first)
	pass.SetPushConstants(pcVertex, 4, []byte{1, 2, 3, 4})
	// The same layout keeps the values: nothing is cleared.
	pass.SetPipeline(second)
	// Another layout starts from zero.
	pass.SetPipeline(other)
	if err := encoder.core.Error(); err != nil {
		t.Fatalf("encoder error = %v", err)
	}
	want := []string{
		"SetPipeline",
		fmt.Sprintf("SetPushConstants(%d, 0, [0 0 0 0 0 0 0 0])", pcVertex),
		fmt.Sprintf("SetPushConstants(%d, 8, [0 0 0 0 0 0 0 0])", pcFragment),
		fmt.Sprintf("SetPushConstants(%d, 4, [1 2 3 4])", pcVertex),
		"SetPipeline",
		"SetPipeline",
		fmt.Sprintf("SetPushConstants(%d, 0, [0 0 0 0 0 0 0 0])", pcVertex),
		fmt.Sprintf("SetPushConstants(%d, 8, [0 0 0 0 0 0 0 0])", pcFragment),
	}
	if !slices.Equal(rig.pass.calls, want) {
		t.Fatalf("backend calls =\n%q\nwant\n%q", rig.pass.calls, want)
	}
}

func TestRenderPassSetPushConstantsValidation(t *testing.T) {
	tests := []struct {
		name     string
		features gputypes.Features
		pipeline bool
		stages   gputypes.ShaderStages
		offset   uint32
		data     []byte
		want     error
	}{
		{"no feature", 0, true, pcVertex, 0, make([]byte, 4), nil},
		{"no pipeline", gputypes.Features(gputypes.FeaturePushConstants), false, pcVertex, 0, make([]byte, 4), core.ErrPushConstantUpload},
		{"outside the stage's range", gputypes.Features(gputypes.FeaturePushConstants), true, pcVertex, 8, make([]byte, 4), core.ErrPushConstantUpload},
		{"misaligned", gputypes.Features(gputypes.FeaturePushConstants), true, pcVertex, 0, make([]byte, 3), core.ErrPushConstantUpload},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rig := newPushConstantRig(t, tt.features)
			encoder, pass := rig.beginPass(t, false)
			if tt.pipeline {
				pass.SetPipeline(pcPipeline(rig, pcRanges()))
			}
			pass.SetPushConstants(tt.stages, tt.offset, tt.data)
			err := encoder.core.Error()
			if tt.want == nil {
				if !core.IsFeatureError(err) {
					t.Fatalf("encoder error = %v, want a feature error", err)
				}
				return
			}
			if !errors.Is(err, tt.want) {
				t.Fatalf("encoder error = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestRenderPassPushConstantsAfterBundle(t *testing.T) {
	rig := newPushConstantRig(t, gputypes.Features(gputypes.FeaturePushConstants))
	pipe := pcPipeline(rig, pcRanges())
	encoder, pass := rig.beginPass(t, false)
	pass.SetPipeline(pipe)
	pass.resetBundleState()
	rig.pass.calls = nil
	// After a bundle the pass's push constants are undefined: setting the
	// same pipeline again clears them.
	pass.SetPipeline(pipe)
	if err := encoder.core.Error(); err != nil {
		t.Fatalf("encoder error = %v", err)
	}
	if len(rig.pass.calls) != 3 {
		t.Fatalf("backend calls = %q, want SetPipeline and two clears", rig.pass.calls)
	}
}

func TestRenderBundleSetPushConstants(t *testing.T) {
	rig := newPushConstantRig(t, gputypes.Features(gputypes.FeaturePushConstants))
	layout := pcRanges()
	first, second := pcPipeline(rig, layout), pcPipeline(rig, layout)

	enc := rig.encoder(t, nil)
	enc.SetPipeline(first)
	data := []byte{9, 9, 9, 9}
	enc.SetPushConstants(pcFragment, 12, data)
	data[0] = 7 // the bundle keeps its own copy
	enc.SetPipeline(second)
	enc.SetPushConstants(pcVertex, 0, nil)
	bundle, err := enc.Finish(nil)
	if err != nil {
		t.Fatalf("Finish() error = %v", err)
	}
	pass := pcTestPass{rig.pass}
	if err := bundle.replay(pass); err != nil {
		t.Fatalf("replay() error = %v", err)
	}
	want := []string{
		"SetPipeline",
		fmt.Sprintf("SetPushConstants(%d, 0, [0 0 0 0 0 0 0 0])", pcVertex),
		fmt.Sprintf("SetPushConstants(%d, 8, [0 0 0 0 0 0 0 0])", pcFragment),
		fmt.Sprintf("SetPushConstants(%d, 12, [9 9 9 9])", pcFragment),
		"SetPipeline",
	}
	if !slices.Equal(rig.pass.calls, want) {
		t.Fatalf("backend calls =\n%q\nwant\n%q", rig.pass.calls, want)
	}
}

func TestRenderBundleSetPushConstantsValidation(t *testing.T) {
	tests := []struct {
		name     string
		features gputypes.Features
		pipeline bool
		stages   gputypes.ShaderStages
		offset   uint32
		size     int
		want     error
	}{
		{"no pipeline", gputypes.Features(gputypes.FeaturePushConstants), false, pcVertex, 0, 4, core.ErrPushConstantUpload},
		{"partial stages", gputypes.Features(gputypes.FeaturePushConstants), true, pcVertex | pcFragment, 0, 4, core.ErrPushConstantUpload},
		{"past the range", gputypes.Features(gputypes.FeaturePushConstants), true, pcFragment, 12, 8, core.ErrPushConstantUpload},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rig := newPushConstantRig(t, tt.features)
			enc := rig.encoder(t, nil)
			if tt.pipeline {
				enc.SetPipeline(pcPipeline(rig, pcRanges()))
			}
			enc.SetPushConstants(tt.stages, tt.offset, make([]byte, tt.size))
			if bundle, err := enc.Finish(nil); bundle != nil || !errors.Is(err, tt.want) {
				t.Fatalf("Finish() = (%v, %v), want %v", bundle, err, tt.want)
			}
		})
	}
	rig := newPushConstantRig(t, 0)
	enc := rig.encoder(t, nil)
	enc.SetPipeline(pcPipeline(rig, nil))
	enc.SetPushConstants(pcVertex, 0, make([]byte, 4))
	if _, err := enc.Finish(nil); !core.IsFeatureError(err) {
		t.Fatalf("Finish() error = %v, want a feature error", err)
	}
}

// pcComputePass records push constant uploads of a compute pass.
type pcComputePass struct {
	hal.ComputePassEncoder
	calls *[]string
}

func (p pcComputePass) SetPushConstants(_ hal.PipelineLayout, stages gputypes.ShaderStages, offset uint32, data []byte) {
	*p.calls = append(*p.calls, fmt.Sprintf("SetPushConstants(%d, %d, %v)", stages, offset, data))
}

func TestComputePassSetPushConstants(t *testing.T) {
	layout := core.NewPushConstantLayout(pcTestLayout{}, []hal.PushConstantRange{
		{Stages: gputypes.ShaderStageCompute, Range: hal.Range{Start: 0, End: 8}},
	})
	pipe := pipeline.NewComputePipeline(&pipeline.ComputePipelineInit{
		PushConstants: layout,
		Ref:           core.NewKindResourceRef(core.ResourceKindComputePipeline, "test", nil),
	})
	var calls []string
	var pcs *pushConstantState
	raw := pcComputePass{calls: &calls}
	setPushConstantLayout(&pcs, raw, nil)
	if pcs != nil {
		t.Fatal("a pipeline without push constants allocated the state")
	}
	if err := pcs.set(raw, gputypes.Features(gputypes.FeaturePushConstants), true, gputypes.ShaderStageCompute, 0, make([]byte, 4)); !errors.Is(err, core.ErrPushConstantUpload) {
		t.Fatalf("set() without a layout = %v, want ErrPushConstantUpload", err)
	}
	pcs.reset()
	pcs.replay(raw)
	setPushConstantLayout(&pcs, raw, pipe.PushConstants())
	if err := pcs.set(raw, gputypes.Features(gputypes.FeaturePushConstants), true, gputypes.ShaderStageCompute, 4, []byte{5, 6, 7, 8}); err != nil {
		t.Fatalf("set() error = %v", err)
	}
	// A new backend pass (after indirect validation) gets every value again.
	pcs.replay(raw)
	stage := gputypes.ShaderStageCompute
	want := []string{
		fmt.Sprintf("SetPushConstants(%d, 0, [0 0 0 0 0 0 0 0])", stage),
		fmt.Sprintf("SetPushConstants(%d, 4, [5 6 7 8])", stage),
		fmt.Sprintf("SetPushConstants(%d, 0, [0 0 0 0 5 6 7 8])", stage),
	}
	if !slices.Equal(calls, want) {
		t.Fatalf("backend calls =\n%q\nwant\n%q", calls, want)
	}
	if err := pcs.set(raw, gputypes.Features(gputypes.FeaturePushConstants), true, gputypes.ShaderStageVertex, 0, make([]byte, 4)); !errors.Is(err, core.ErrPushConstantUpload) {
		t.Fatalf("set() for the vertex stage = %v, want ErrPushConstantUpload", err)
	}
}
