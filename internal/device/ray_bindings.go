//go:build !(js && wasm)

package device

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/core"
	"github.com/trogonengine/gpu/internal/nativefeature"
	"github.com/trogonengine/gpu/internal/resource"
	"github.com/trogonengine/shader/ir"
	"github.com/trogonengine/shader/valid"
)

// rayStages are the stages a scene can be visible to.
var rayStages = [...]gputypes.ShaderStages{gputypes.ShaderStageVertex, gputypes.ShaderStageFragment, gputypes.ShaderStageCompute,
	nativefeature.ShaderStageTask, nativefeature.ShaderStageMesh}

// rayBindings tracks both the individual and the combined stage limits,
// first in a single layout and then across the entire pipeline.
type rayBindings struct {
	scenes, buffers [len(rayStages)]uint32
}

func (r *rayBindings) add(entries []gputypes.BindGroupLayoutEntry, features gputypes.Features, limits gputypes.Limits) error {
	for _, e := range entries {
		if e.AccelerationStructure != nil {
			if err := checkRayLayout(e, features); err != nil {
				return err
			}
		}
		if e.AccelerationStructure == nil && e.Buffer == nil {
			continue
		}
		for i, stage := range rayStages {
			if e.Visibility&stage == 0 {
				continue
			}
			if e.AccelerationStructure != nil {
				r.scenes[i]++
			} else {
				r.buffers[i]++
			}
			if r.scenes[i] > limits.MaxAccelerationStructuresPerShaderStage {
				return fmt.Errorf("wgpu: acceleration structure count exceeds per-stage limit %d", limits.MaxAccelerationStructuresPerShaderStage)
			}
			if r.scenes[i] > 0 && r.scenes[i]+r.buffers[i] > limits.MaxBuffersAndAccelerationStructuresPerShaderStage {
				return fmt.Errorf("wgpu: buffers and acceleration structures exceed per-stage limit %d", limits.MaxBuffersAndAccelerationStructuresPerShaderStage)
			}
		}
	}
	return nil
}

// validateRayShader prevents a scene or a texture array from being interpreted
// as an unrelated descriptor type. Only check globals used by this WGSL entry point. Raw
// SPIR-V has no shader IR here and must supply an explicit matching layout.
func validateRayShader(mod *ir.Module, info valid.ModuleInfo, index int, layout *resource.PipelineLayout, stage gputypes.ShaderStages) error {
	if mod == nil || index < 0 {
		return nil
	}
	uses := info.EntryPoints[index].GlobalUses
	groups := layout.BindGroupLayouts()
	for i, g := range mod.GlobalVariables {
		if g.Binding == nil || i >= len(uses) || uses[i] == 0 {
			continue
		}
		if err := checkBindingArray(&g, mod.Types[g.Type].Inner, groups); err != nil {
			return err
		}
		b := g.Binding
		_, expects := mod.Types[g.Type].Inner.(ir.AccelerationStructureType)
		var declared bool
		if uint64(b.Group) < uint64(len(groups)) {
			for _, entry := range groups[b.Group].Entries() {
				if entry.Binding == b.Binding && entry.AccelerationStructure != nil {
					declared = true
					if entry.Visibility&stage == 0 {
						return fmt.Errorf("wgpu: acceleration structure @group(%d) @binding(%d) not visible to this stage", b.Group, b.Binding)
					}
					break
				}
			}
		}
		if declared != expects {
			return fmt.Errorf("wgpu: acceleration structure mismatch at @group(%d) @binding(%d)", b.Group, b.Binding)
		}
	}
	return nil
}

func checkRayLayout(e gputypes.BindGroupLayoutEntry, features gputypes.Features) error {
	if err := core.RequireFeature(features, gputypes.FeatureRayQuery, "acceleration structure binding"); err != nil {
		return err
	}
	if e.AccelerationStructure.VertexReturn {
		return fmt.Errorf("wgpu: scene binding %d does not support vertex return", e.Binding)
	}
	if e.Buffer != nil || e.Sampler != nil || e.Texture != nil || e.StorageTexture != nil {
		return fmt.Errorf("wgpu: conflicting types at acceleration structure binding %d", e.Binding)
	}
	return nil
}

func dropSceneBindings(entries []BindGroupEntry) {
	for i := range entries {
		if entries[i].SceneRef != nil {
			entries[i].SceneRef.Drop()
			entries[i].SceneRef = nil
			entries[i].AccelerationStructure = nil
		}
	}
}
