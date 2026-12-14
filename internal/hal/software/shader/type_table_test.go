//go:build !(js && wasm)

package shader

import "testing"

// TestTypeTableMatchesTypes: the type table ParseModule builds answers what
// the Types map does, for every ID up to the module's bound.
func TestTypeTableMatchesTypes(t *testing.T) {
	m := compileNaga(t, `
struct S { a: vec3f, b: array<u32, 3>, c: mat2x2f, d: i32, e: vec2<bool> }
@group(0) @binding(0) var<storage, read_write> out: array<S>;
var<private> p: vec4i;
@compute @workgroup_size(1)
fn main() {
    var s: S;
    var b = vec2<bool>(true, false);
    s.d = p.x + 1;
    s.e = b;
    out[0] = s;
}
`)
	if m.typeTab == nil {
		t.Fatal("ParseModule built no type table")
	}
	byMap := &Module{Types: m.Types}
	for id := range m.Bound + 2 {
		if got, want := m.typeInfo(id), byMap.typeInfo(id); got != want {
			t.Errorf("typeInfo(%d) = %p, want %p", id, got, want)
		}
		if got, want := m.typeShape(id), byMap.typeShape(id); got != want {
			t.Errorf("typeShape(%d) = %v, want %v", id, got, want)
		}
		if got, want := m.PointeeType(id), byMap.PointeeType(id); got != want {
			t.Errorf("PointeeType(%d) = %p, want %p", id, got, want)
		}
		if got, want := m.zeroValue(id), byMap.zeroValue(id); !sameZero(got, want) {
			t.Errorf("zeroValue(%d) = %+v, want %+v", id, got, want)
		}
	}
}

// sameZero reports whether two zero values have the same tags and lanes,
// element by element for a composite.
func sameZero(a, b Value) bool {
	if a.Tag != TagArray || b.Tag != TagArray {
		return valuesEqual(a, b)
	}
	ea, eb := a.AsArray(), b.AsArray()
	if len(ea) != len(eb) {
		return false
	}
	for i := range ea {
		if !sameZero(ea[i], eb[i]) {
			return false
		}
	}
	return true
}
