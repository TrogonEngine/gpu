//go:build !(js && wasm)

package core

import (
	"strings"
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/shader/ir"
)

func TestMeshDraw(t *testing.T) {
	limit := MeshDraw{PerAxis: [3]uint32{1 << 22, 65535, 65535}, Total: 1 << 22}
	for _, c := range []struct {
		n    [3]uint32
		want string
	}{
		{[3]uint32{1 << 22, 1, 1}, ""},
		{[3]uint32{0, 65535, 65535}, ""},
		{[3]uint32{65535, 65535, 0}, ""},
		{[3]uint32{2048, 2048, 1}, ""},
		{[3]uint32{1, 65536, 1}, "each axis"},
		{[3]uint32{2049, 2048, 1}, "altogether"},
		{[3]uint32{2048, 2048, 2}, "altogether"},
		{[3]uint32{1 << 22, 65535, 65535}, "altogether"}, // past 32 bits
	} {
		err := limit.Validate(c.n[0], c.n[1], c.n[2])
		if (err == nil) != (c.want == "") || err != nil && !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: got %v, want %q", c.n, err, c.want)
		}
	}
}

func TestValidateMeshShader(t *testing.T) {
	limits := hal.MeshLimits{MaxTaskWorkgroupSize: [3]uint32{128, 128, 128}, MaxTaskInvocations: 128, MaxMeshWorkgroupSize: [3]uint32{64, 128, 128},
		MaxMeshInvocations: 128, MaxTaskPayloadSize: 64, MaxTaskWorkgroupStorageSize: 100, MaxMeshWorkgroupStorageSize: 200,
		MaxTaskMemorySize: 150, MaxMeshMemorySize: 210, MaxMeshVertices: 64, MaxMeshPrimitives: 126}
	u32 := ir.ScalarType{Kind: ir.ScalarUint, Width: 4}
	size := func(n uint32) ir.ArraySize { return ir.ArraySize{Constant: &n} }
	module := &ir.Module{Types: []ir.Type{{Inner: u32}, {Inner: ir.ArrayType{Base: 0, Size: size(16), Stride: 4}}, {Inner: ir.ArrayType{Base: 0, Size: size(17), Stride: 4}}},
		GlobalVariables: []ir.GlobalVariable{{Type: 1}, {Type: 2}}}
	fits, large := ir.GlobalVariableHandle(0), ir.GlobalVariableHandle(1)
	for name, c := range map[string]struct {
		ep      ir.EntryPoint
		storage uint64
		size    uint32
		want    string
	}{
		"mesh":        {ir.EntryPoint{Stage: ir.StageMesh, Workgroup: [3]uint32{64, 2, 1}, MeshInfo: &ir.MeshStageInfo{MaxVertices: 64, MaxPrimitives: 126}}, 200, 0, ""},
		"task":        {ir.EntryPoint{Stage: ir.StageTask, Workgroup: [3]uint32{128, 1, 1}, TaskPayload: &fits}, 86, 64, ""},
		"axis":        {ir.EntryPoint{Stage: ir.StageMesh, Workgroup: [3]uint32{65, 1, 1}}, 0, 0, "is not within"},
		"zero":        {ir.EntryPoint{Stage: ir.StageTask, Workgroup: [3]uint32{0, 1, 1}}, 0, 0, "is not within"},
		"invocations": {ir.EntryPoint{Stage: ir.StageMesh, Workgroup: [3]uint32{64, 3, 1}}, 0, 0, "192 invocations"},
		"vertices":    {ir.EntryPoint{Stage: ir.StageMesh, Workgroup: [3]uint32{1, 1, 1}, MeshInfo: &ir.MeshStageInfo{MaxVertices: 65, MaxPrimitives: 1}}, 0, 0, "65 vertices"},
		"primitives":  {ir.EntryPoint{Stage: ir.StageMesh, Workgroup: [3]uint32{1, 1, 1}, MeshInfo: &ir.MeshStageInfo{MaxVertices: 1, MaxPrimitives: 127}}, 0, 0, "127 primitives"},
		"payload":     {ir.EntryPoint{Stage: ir.StageTask, Workgroup: [3]uint32{1, 1, 1}, TaskPayload: &large}, 0, 0, "68 bytes"},
		"task total":  {ir.EntryPoint{Stage: ir.StageTask, Workgroup: [3]uint32{1, 1, 1}, TaskPayload: &fits}, 87, 0, "151 bytes"},
		"mesh total":  {ir.EntryPoint{Stage: ir.StageMesh, Workgroup: [3]uint32{1, 1, 1}, TaskPayload: &fits}, 147, 0, "211 bytes"},
		"task alone":  {ir.EntryPoint{Stage: ir.StageTask, Workgroup: [3]uint32{1, 1, 1}}, 100, 0, ""},
		"memory":      {ir.EntryPoint{Stage: ir.StageTask, Workgroup: [3]uint32{1, 1, 1}}, 101, 0, "101 bytes"},
	} {
		got, err := ValidateMeshShader(module, &c.ep, c.storage, limits)
		if got != c.size || (err == nil) != (c.want == "") || err != nil && !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %d, %v, want %d, %q", name, got, err, c.size, c.want)
		}
	}
}
