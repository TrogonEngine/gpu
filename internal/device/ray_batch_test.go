//go:build !(js && wasm)

package device

import (
	"math"
	"testing"
)

func TestValidateRayBatch(t *testing.T) {
	valid := [8]float32{1, 2, 3, 0, 0, -2, 0, 10}
	if err := validateRayBatch([][8]float32{valid}); err != nil {
		t.Fatal(err)
	}
	for i, v := range map[int]float32{0: float32(math.NaN()), 1: float32(math.Inf(-1)), 3: -1, 5: 0, 7: 0} {
		bad := valid
		bad[i] = v
		if validateRayBatch([][8]float32{valid, bad}) == nil {
			t.Errorf("accepted %v", bad)
		}
	}
}
