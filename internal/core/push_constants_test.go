//go:build !(js && wasm)

package core

import (
	"errors"
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

const (
	pcVertex   = gputypes.ShaderStageVertex
	pcFragment = gputypes.ShaderStageFragment
	pcCompute  = gputypes.ShaderStageCompute
)

func pcRange(stages gputypes.ShaderStages, start, end uint32) hal.PushConstantRange {
	return hal.PushConstantRange{Stages: stages, Range: hal.Range{Start: start, End: end}}
}

func TestValidatePushConstantRanges(t *testing.T) {
	limits := gputypes.DefaultLimits()
	limits.MaxPushConstantSize = 128
	tests := []struct {
		name   string
		ranges []hal.PushConstantRange
		ok     bool
	}{
		{"none", nil, true},
		{"one", []hal.PushConstantRange{pcRange(pcVertex, 0, 16)}, true},
		{"overlapping stages apart", []hal.PushConstantRange{pcRange(pcVertex, 0, 16), pcRange(pcFragment, 8, 128)}, true},
		{"two ranges one stage", []hal.PushConstantRange{pcRange(pcVertex, 0, 16), pcRange(pcVertex|pcFragment, 16, 32)}, false},
		{"no stage", []hal.PushConstantRange{pcRange(0, 0, 16)}, false},
		{"misaligned start", []hal.PushConstantRange{pcRange(pcVertex, 2, 16)}, false},
		{"misaligned end", []hal.PushConstantRange{pcRange(pcVertex, 0, 6)}, false},
		{"empty", []hal.PushConstantRange{pcRange(pcVertex, 8, 8)}, false},
		{"reversed", []hal.PushConstantRange{pcRange(pcVertex, 16, 8)}, false},
		{"past limit", []hal.PushConstantRange{pcRange(pcCompute, 0, 132)}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidatePushConstantRanges(tt.ranges, &limits)
			if tt.ok && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !tt.ok && !errors.Is(err, ErrPushConstantRange) {
				t.Fatalf("error = %v, want ErrPushConstantRange", err)
			}
		})
	}
}

func TestValidatePipelineLayoutDescriptorPushConstantRanges(t *testing.T) {
	limits := gputypes.DefaultLimits()
	limits.MaxPushConstantSize = 16
	desc := &hal.PipelineLayoutDescriptor{PushConstantRanges: []hal.PushConstantRange{pcRange(pcVertex, 0, 32)}}
	err := ValidatePipelineLayoutDescriptor(desc, limits, gputypes.Features(gputypes.FeaturePushConstants))
	if !errors.Is(err, ErrPushConstantRange) {
		t.Fatalf("error = %v, want ErrPushConstantRange", err)
	}
}

func TestPushConstantLayoutValidateUpload(t *testing.T) {
	// Vertex sees [0, 16), fragment [8, 32): [8, 16) is shared.
	layout := NewPushConstantLayout(nil, []hal.PushConstantRange{pcRange(pcVertex, 0, 16), pcRange(pcFragment, 8, 32)})
	tests := []struct {
		name   string
		stages gputypes.ShaderStages
		offset uint32
		size   uint32
		ok     bool
	}{
		{"vertex only bytes", pcVertex, 0, 8, true},
		{"fragment only bytes", pcFragment, 16, 16, true},
		{"shared bytes both stages", pcVertex | pcFragment, 8, 8, true},
		{"shared bytes one stage", pcVertex, 8, 8, false},
		{"vertex past its range", pcVertex, 0, 20, false},
		{"both stages past vertex range", pcVertex | pcFragment, 8, 16, false},
		{"stage without range", pcCompute, 0, 4, false},
		{"misaligned offset", pcVertex, 2, 4, false},
		{"misaligned size", pcVertex, 0, 6, false},
		{"empty in range", pcVertex, 4, 0, true},
		{"no stages", 0, 0, 4, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := layout.ValidateUpload(tt.stages, tt.offset, tt.size)
			if tt.ok && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !tt.ok && !errors.Is(err, ErrPushConstantUpload) {
				t.Fatalf("error = %v, want ErrPushConstantUpload", err)
			}
		})
	}
}

func TestPushConstantLayoutNil(t *testing.T) {
	if NewPushConstantLayout(nil, nil) != nil {
		t.Fatal("NewPushConstantLayout without ranges is not nil")
	}
	var layout *PushConstantLayout
	if layout.HAL() != nil || layout.Size() != 0 || layout.Spans() != nil {
		t.Fatal("nil layout is not empty")
	}
	if err := layout.ValidateUpload(pcVertex, 0, 4); !errors.Is(err, ErrPushConstantUpload) {
		t.Fatalf("error = %v, want ErrPushConstantUpload", err)
	}
}

func TestPushConstantLayoutSpans(t *testing.T) {
	ranges := []hal.PushConstantRange{pcRange(pcVertex, 0, 16), pcRange(pcFragment, 8, 32), pcRange(pcCompute, 48, 64)}
	layout := NewPushConstantLayout(nil, ranges)
	want := []PushConstantSpan{
		{Stages: pcVertex, Offset: 0, Size: 8},
		{Stages: pcVertex | pcFragment, Offset: 8, Size: 8},
		{Stages: pcFragment, Offset: 16, Size: 16},
		{Stages: pcCompute, Offset: 48, Size: 16},
	}
	if got := layout.Spans(); !slices.Equal(got, want) {
		t.Fatalf("Spans = %+v, want %+v", got, want)
	}
	if layout.Size() != 64 {
		t.Fatalf("Size = %d, want 64", layout.Size())
	}
	// The layout keeps its own ranges.
	ranges[0].Range.End = 4
	if err := layout.ValidateUpload(pcVertex, 0, 8); err != nil {
		t.Fatalf("layout follows the caller's slice: %v", err)
	}
	// Ranges that meet with the same stages merge.
	merged := NewPushConstantLayout(nil, []hal.PushConstantRange{pcRange(pcVertex|pcFragment, 0, 16)})
	if got := merged.Spans(); len(got) != 1 || got[0].Size != 16 {
		t.Fatalf("Spans = %+v, want one span of 16 bytes", got)
	}
}

func TestPushConstantLayoutValidateShader(t *testing.T) {
	layout := NewPushConstantLayout(nil, []hal.PushConstantRange{pcRange(pcVertex, 16, 32), pcRange(pcCompute, 0, 8)})
	for _, tt := range []struct {
		name   string
		layout *PushConstantLayout
		stage  gputypes.ShaderStages
		size   uint32
		ok     bool
	}{
		{"reads none", nil, pcFragment, 0, true},
		{"within the range", layout, pcVertex, 32, true},
		{"within compute", layout, pcCompute, 8, true},
		{"variable longer than the range", layout, pcCompute, 12, true},
		{"stage without a range", layout, pcFragment, 4, false},
		{"layout without ranges", nil, pcVertex, 4, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.layout.ValidateShader(tt.stage, tt.size)
			if tt.ok != (err == nil) || (err != nil && !errors.Is(err, ErrPushConstantRange)) {
				t.Fatalf("ValidateShader = %v, want ok %v", err, tt.ok)
			}
		})
	}
}
