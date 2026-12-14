//go:build !(js && wasm)

package shader

import (
	"math"
	"testing"
)

// TestScalarFastPathsMatchLanePaths: the interpreter's scalar fast paths
// give what the lane-wise ops give for the same scalars.
func TestScalarFastPathsMatchLanePaths(t *testing.T) {
	words := []uint32{0, 1, 2, 31, 32, 33, 0x7fffffff, 0x80000000, 0xffffffff, 0xdeadbeef}
	intOps := []uint16{OpIAdd, OpISub, OpIMul, OpBitwiseAnd, OpBitwiseOr, OpBitwiseXor,
		OpShiftLeftLogical, OpShiftRightLogical, OpShiftRightArithmetic}
	cmpOps := []uint16{OpIEqual, OpINotEqual, OpULessThan, OpUGreaterThan, OpULessThanEqual,
		OpUGreaterThanEqual, OpSLessThan, OpSGreaterThan, OpSLessThanEqual, OpSGreaterThanEqual}
	for _, k := range []laneKind{kindUint, kindSint} {
		s := shapeOf(k, 1)
		for _, x := range words {
			for _, y := range words {
				a, b := scalarOfKind(k, x), scalarOfKind(k, y)
				for _, op := range intOps {
					got := scalarOfKind(s.kind(), intBinaryWord(op, x, y))
					if want := intBinary(op, s, a, b); got != want {
						t.Errorf("op %d kind %d (%#x, %#x) = %+v, want %+v", op, k, x, y, got, want)
					}
				}
				for _, op := range cmpOps {
					got := ValBool(compareWord(op, x, y))
					if want := intCompare(op, shapeBool, a, b); got != want {
						t.Errorf("compare %d kind %d (%#x, %#x) = %+v, want %+v", op, k, x, y, got, want)
					}
				}
			}
		}
	}
	nan := float32(math.NaN())
	floats := []float32{0, float32(math.Copysign(0, -1)), 1, -1.5, nan, float32(math.Inf(1))}
	fcmpOps := []uint16{OpFOrdEqual, OpFOrdLessThan, OpFOrdGreaterThan, OpFOrdLessThanEqual,
		OpFOrdGreaterThanEqual, OpFOrdNotEqual, OpFUnordNotEqual}
	for _, x := range floats {
		for _, y := range floats {
			for _, op := range fcmpOps {
				got := ValBool(compareFloat(op, x, y))
				if want := floatCompare(op, shapeBool, ValFloat(x), ValFloat(y)); got != want {
					t.Errorf("fcompare %d (%v, %v) = %+v, want %+v", op, x, y, got, want)
				}
			}
		}
	}
}

// TestBranchTablesMatchLabels: the per-instruction branch targets and block
// labels ParseModule builds agree with the label map and a backward scan.
func TestBranchTablesMatchLabels(t *testing.T) {
	m := compileNaga(t, `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
fn f(x: u32) -> u32 {
    var r = 0u;
    for (var i = 0u; i < x; i = i + 1u) {
        if (i % 3u == 0u) { continue; }
        switch (i % 4u) {
            case 0u: { r = r + 1u; }
            case 1u, 2u: { r = r ^ i; }
            default: { if (r > 100u) { break; } }
        }
    }
    return r;
}
@compute @workgroup_size(1)
fn main() {
    out[0] = f(10u) + f(20u);
}
`)
	for id, fn := range m.FunctionsByID {
		if fn.blockLabel == nil || fn.branchTo == nil {
			t.Fatalf("function %d: no branch tables", id)
		}
		byScan := &interpreter{fn: &Function{Instructions: fn.Instructions, Labels: fn.Labels}}
		for pc, inst := range fn.Instructions {
			interp := &interpreter{fn: fn}
			if got, want := interp.currentBlockLabel(pc), byScan.currentBlockLabel(pc); got != want {
				t.Errorf("function %d pc %d: block %d, want %d", id, pc, got, want)
			}
			var labels []uint32
			switch inst.Opcode {
			case OpBranch:
				labels = inst.Operands[:1]
			case OpBranchConditional:
				labels = inst.Operands[1:3]
			}
			for which, label := range labels {
				gotIdx, gotOK := fn.branchTarget(pc, which, label)
				wantIdx, wantOK := byScan.fn.branchTarget(pc, which, label)
				if gotIdx != wantIdx || gotOK != wantOK {
					t.Errorf("function %d pc %d target %d: %d %v, want %d %v", id, pc, which, gotIdx, gotOK, wantIdx, wantOK)
				}
			}
		}
	}
}
