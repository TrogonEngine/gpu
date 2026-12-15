// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package software

import (
	"encoding/binary"
	"maps"
	"math"
	"slices"

	"github.com/trogonengine/gpu/internal/hal/software/shader"
	"github.com/trogonengine/shader/ir"
)

// stageKey identifies one specialization of a shader module with overrides:
// what stageModule specializes, generates SPIR-V for and parses depends on
// nothing else.
type stageKey struct {
	stage     ir.ShaderStage
	entry     string
	constants string // constantsKey of the stage's pipeline constants
}

// maxCachedStages bounds the specializations a shader module keeps, so a
// program creating pipelines with ever new constants does not grow it
// without limit; past it, stages are specialized without being kept.
const maxCachedStages = 64

// constantsKey encodes pipeline constants in a form that is the same for
// equal maps whatever their iteration order: each name, by sorted name,
// with its length, then the bits of its value. Values with different bits
// (0 and -0, NaNs) get different keys, which only costs a specialization.
func constantsKey(constants map[string]float64) string {
	if len(constants) == 0 {
		return ""
	}
	var b []byte
	for _, name := range slices.Sorted(maps.Keys(constants)) {
		b = binary.AppendUvarint(b, uint64(len(name)))
		b = append(b, name...)
		b = binary.LittleEndian.AppendUint64(b, math.Float64bits(constants[name]))
	}
	return string(b)
}

// cachedStage returns the stage specialized earlier for key, or nil.
func (sm *ShaderModule) cachedStage(key stageKey) *shader.Module {
	sm.stagesMu.Lock()
	defer sm.stagesMu.Unlock()
	return sm.stages[key]
}

// storeStage keeps parsed, the stage specialized for key, and returns the
// module pipelines of key share: parsed, or the one another goroutine
// stored first while this one specialized.
func (sm *ShaderModule) storeStage(key stageKey, parsed *shader.Module) *shader.Module {
	sm.stagesMu.Lock()
	defer sm.stagesMu.Unlock()
	if prev := sm.stages[key]; prev != nil {
		return prev
	}
	if len(sm.stages) >= maxCachedStages {
		return parsed
	}
	if sm.stages == nil {
		sm.stages = make(map[stageKey]*shader.Module)
	}
	sm.stages[key] = parsed
	return parsed
}
