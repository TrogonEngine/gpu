//go:build !(js && wasm)

package hal

import (
	"testing"

	"github.com/gogpu/gputypes"
)

func TestPushConstantRangesOf(t *testing.T) {
	if PushConstantRangesOf(nil) != nil {
		t.Fatal("no ranges did not convert to nil")
	}
	got := PushConstantRangesOf([]gputypes.PushConstantRange{{Stages: gputypes.ShaderStageCompute, Start: 4, End: 12}})
	if len(got) != 1 || got[0].Stages != gputypes.ShaderStageCompute || got[0].Range != (Range{Start: 4, End: 12}) {
		t.Fatalf("PushConstantRangesOf = %+v", got)
	}
}
