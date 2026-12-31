//go:build !(js && wasm)

package device

import (
	"math"
	"testing"
)

func TestValidateRayBatch(t *testing.T) {
	valid := [8]float32{1, 2, 3, 0, 0, -2, 0, 10}
	if n, err := validateRayBatch([][8]float32{valid}); n != 1 || err != nil {
		t.Fatalf("valid ray count %d: %v", n, err)
	}
	for i, v := range map[int]float32{0: float32(math.NaN()), 1: float32(math.Inf(-1)), 3: -1, 5: 0, 7: 0} {
		bad := valid
		bad[i] = v
		if _, err := validateRayBatch([][8]float32{valid, bad}); err == nil {
			t.Errorf("accepted %v", bad)
		}
	}
}
