//go:build !(js && wasm)

package core

import (
	"errors"
	"fmt"
	"slices"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// Push constants (FeaturePushConstants, a native-only extension): a pipeline
// layout declares byte ranges, each visible to a set of shader stages, and a
// pass or bundle writes them with SetPushConstants. Shaders read them from
// var<immediate> (naga's name for push_constant). The validation follows
// Rust wgpu-core: create_pipeline_layout and
// PipelineLayout::validate_push_constant_ranges.

// PushConstantAlignment is the alignment of a push constant range's start
// and end, and of a SetPushConstants offset and size (Rust
// wgpu-types PUSH_CONSTANT_ALIGNMENT).
const PushConstantAlignment = 4

// Sentinels of push constant validation, wrapped with the details.
var (
	// ErrPushConstantRange is wrapped by a pipeline layout whose push
	// constant ranges are invalid.
	ErrPushConstantRange = errors.New("invalid push constant range")

	// ErrPushConstantUpload is wrapped by a SetPushConstants call that the
	// pipeline layout's ranges do not allow.
	ErrPushConstantUpload = errors.New("invalid push constant upload")
)

// ValidatePushConstantRanges checks the push constant ranges of a pipeline
// layout: each range is aligned, not empty, ends within
// limits.MaxPushConstantSize, and no shader stage is in two ranges.
// Matches Rust wgpu-core Device::create_pipeline_layout
// (MoreThanOnePushConstantRangePerStage, PushConstantRangeTooLarge,
// MisalignedPushConstantRange).
func ValidatePushConstantRanges(ranges []hal.PushConstantRange, limits *gputypes.Limits) error {
	var used gputypes.ShaderStages
	for i, r := range ranges {
		if r.Stages&used != 0 {
			return fmt.Errorf("%w: range %d: stages %v are already in another range", ErrPushConstantRange, i, r.Stages&used)
		}
		used |= r.Stages
		if r.Stages == 0 {
			return fmt.Errorf("%w: range %d has no shader stage", ErrPushConstantRange, i)
		}
		if r.Range.Start%PushConstantAlignment != 0 || r.Range.End%PushConstantAlignment != 0 {
			return fmt.Errorf("%w: range %d [%d, %d) is not aligned to %d bytes",
				ErrPushConstantRange, i, r.Range.Start, r.Range.End, PushConstantAlignment)
		}
		if r.Range.Start >= r.Range.End {
			return fmt.Errorf("%w: range %d [%d, %d) is empty", ErrPushConstantRange, i, r.Range.Start, r.Range.End)
		}
		if r.Range.End > limits.MaxPushConstantSize {
			return fmt.Errorf("%w: range %d [%d, %d) ends past maxPushConstantSize %d",
				ErrPushConstantRange, i, r.Range.Start, r.Range.End, limits.MaxPushConstantSize)
		}
	}
	return nil
}

// PushConstantSpan is a byte range of push constants and the exact set of
// stages whose ranges cover it.
type PushConstantSpan struct {
	Stages gputypes.ShaderStages
	Offset uint32
	Size   uint32
}

// PushConstantLayout is the push constant part of a pipeline layout: the HAL
// layout a backend writes them through and the declared ranges. A pipeline
// layout without ranges has none (nil), and every method of a nil layout
// treats it as empty.
type PushConstantLayout struct {
	hal    hal.PipelineLayout
	ranges []hal.PushConstantRange
	spans  []PushConstantSpan
	size   uint32
}

// NewPushConstantLayout returns the push constant layout of a validated
// pipeline layout, or nil when ranges is empty. It keeps its own copy of
// ranges.
func NewPushConstantLayout(halLayout hal.PipelineLayout, ranges []hal.PushConstantRange) *PushConstantLayout {
	if len(ranges) == 0 {
		return nil
	}
	l := &PushConstantLayout{hal: halLayout, ranges: slices.Clone(ranges)}
	for _, r := range ranges {
		l.size = max(l.size, r.Range.End)
	}
	l.spans = nonOverlappingSpans(ranges)
	return l
}

// HAL returns the HAL pipeline layout, or nil.
func (l *PushConstantLayout) HAL() hal.PipelineLayout {
	if l == nil {
		return nil
	}
	return l.hal
}

// Size is the end of the last range: the bytes a copy of all push constants
// takes.
func (l *PushConstantLayout) Size() uint32 {
	if l == nil {
		return 0
	}
	return l.size
}

// Spans returns the ranges cut at every range boundary, each piece with the
// exact stages that see it: the uploads that set every push constant once,
// each with the stage flags Vulkan requires for its bytes. Read-only.
// Matches Rust wgpu-core compute_nonoverlapping_ranges.
func (l *PushConstantLayout) Spans() []PushConstantSpan {
	if l == nil {
		return nil
	}
	return l.spans
}

// ValidateUpload checks a SetPushConstants of size bytes at offset for
// stages: offset and size aligned, every stage given in a range that holds
// all the bytes, and every range the bytes touch fully covered by stages.
// Matches Rust wgpu-core PipelineLayout::validate_push_constant_ranges and
// the alignment checks of the set_push_constants commands.
func (l *PushConstantLayout) ValidateUpload(stages gputypes.ShaderStages, offset, size uint32) error {
	if offset%PushConstantAlignment != 0 {
		return fmt.Errorf("%w: offset %d is not a multiple of %d", ErrPushConstantUpload, offset, PushConstantAlignment)
	}
	if size%PushConstantAlignment != 0 {
		return fmt.Errorf("%w: size %d is not a multiple of %d", ErrPushConstantUpload, size, PushConstantAlignment)
	}
	end := uint64(offset) + uint64(size)
	var used gputypes.ShaderStages
	var ranges []hal.PushConstantRange
	if l != nil {
		ranges = l.ranges
	}
	for i, r := range ranges {
		switch {
		case stages&r.Stages == r.Stages:
			if uint64(r.Range.Start) > uint64(offset) || end > uint64(r.Range.End) {
				return fmt.Errorf("%w: bytes [%d, %d) are outside range %d [%d, %d) of stages %v",
					ErrPushConstantUpload, offset, end, i, r.Range.Start, r.Range.End, r.Stages)
			}
			used |= r.Stages
		case stages&r.Stages != 0:
			return fmt.Errorf("%w: stages %v cover only part of range %d, whose stages are %v",
				ErrPushConstantUpload, stages, i, r.Stages)
		}
		if uint64(offset) < uint64(r.Range.End) && uint64(r.Range.Start) < end && stages&r.Stages != r.Stages {
			return fmt.Errorf("%w: bytes [%d, %d) touch range %d of stages %v, not all given",
				ErrPushConstantUpload, offset, end, i, r.Stages)
		}
	}
	if used != stages {
		return fmt.Errorf("%w: stages %v are in no push constant range of the pipeline layout",
			ErrPushConstantUpload, stages&^used)
	}
	return nil
}

// nonOverlappingSpans cuts ranges at every start and end and returns the
// pieces some range covers, with the stages of every range that covers
// them; neighbouring pieces with the same stages are merged.
func nonOverlappingSpans(ranges []hal.PushConstantRange) []PushConstantSpan {
	cuts := make([]uint32, 0, 2*len(ranges))
	for _, r := range ranges {
		cuts = append(cuts, r.Range.Start, r.Range.End)
	}
	slices.Sort(cuts)
	cuts = slices.Compact(cuts)
	var spans []PushConstantSpan
	for i := 0; i+1 < len(cuts); i++ {
		lo, hi := cuts[i], cuts[i+1]
		var stages gputypes.ShaderStages
		for _, r := range ranges {
			if r.Range.Start <= lo && hi <= r.Range.End {
				stages |= r.Stages
			}
		}
		if stages == 0 {
			continue
		}
		if n := len(spans); n > 0 && spans[n-1].Stages == stages && spans[n-1].Offset+spans[n-1].Size == lo {
			spans[n-1].Size += hi - lo
			continue
		}
		spans = append(spans, PushConstantSpan{Stages: stages, Offset: lo, Size: hi - lo})
	}
	return spans
}

// ValidateShader checks that a shader stage reading size bytes of push
// constants has a range for the stage. A stage that reads none passes.
// Vulkan requires a range for every push constant block a shader declares
// (VUID-VkGraphicsPipelineCreateInfo-layout-07987), and the other backends
// find no data for it. size is not compared with the range: the variable
// spans every stage's bytes and each stage may read only its own members,
// which only a per-member analysis would tell apart.
func (l *PushConstantLayout) ValidateShader(stage gputypes.ShaderStages, size uint32) error {
	if size == 0 {
		return nil
	}
	var ranges []hal.PushConstantRange
	if l != nil {
		ranges = l.ranges
	}
	for _, r := range ranges {
		if r.Stages&stage != 0 {
			return nil
		}
	}
	return fmt.Errorf("%w: the %v shader reads push constants, but the pipeline layout has no range for the stage",
		ErrPushConstantRange, stage)
}
