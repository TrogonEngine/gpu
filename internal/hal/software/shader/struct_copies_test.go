//go:build !(js && wasm)

package shader

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	naga "github.com/trogonengine/shader"
)

// TestArenaGrowsToTheLastInvocation pins the arena's growth: an invocation
// that takes more than a buffer holds gets the excess from the heap, and the
// next invocation of the same interpreter starts with a buffer that fits it,
// so a draw or dispatch allocates for that only once. A buffer never grows
// past its Max size.
func TestArenaGrowsToTheLastInvocation(t *testing.T) {
	interp := &interpreter{}
	parent := &Pointer{}
	take := func(arrays, subs, bufPtrs, sampled int) {
		for range arrays {
			interp.allocArray(1)
		}
		for range subs {
			interp.allocSubPointer(parent, 1)
		}
		for range bufPtrs {
			interp.allocBufferPointer(BufferPointer{})
		}
		for range sampled {
			interp.allocSampledImage(Value{}, Value{})
		}
	}
	sizes := func() [4]int {
		inv := interp.inv
		return [4]int{len(inv.arrays), len(inv.subs), len(inv.bufPtrs), len(inv.sampled)}
	}

	interp.beginInvocation()
	take(invArrayCap+10, invSubCap+3, invBufPtrCap+5, invSampledImageCap+1)
	interp.beginInvocation()
	want := [4]int{invArrayCap + 10, invSubCap + 3, invBufPtrCap + 5, invSampledImageCap + 1}
	if got := sizes(); got != want {
		t.Fatalf("arena sizes after an overflowing invocation = %v, want %v", got, want)
	}
	n := testing.AllocsPerRun(20, func() {
		interp.beginInvocation()
		take(invArrayCap+10, invSubCap+3, invBufPtrCap+5, invSampledImageCap+1)
	})
	if n != 0 {
		t.Fatalf("an invocation the arena has grown to allocated %.1f times, want 0", n)
	}

	// An invocation that fits leaves the sizes alone.
	interp.beginInvocation()
	take(1, 1, 1, 1)
	interp.beginInvocation()
	if got := sizes(); got != want {
		t.Fatalf("arena sizes after a small invocation = %v, want %v", got, want)
	}

	// Growth stops at the Max sizes.
	interp.beginInvocation()
	take(2*invArrayMax, 2*invSubMax, 2*invBufPtrMax, 2*invSampledImageMax)
	interp.beginInvocation()
	want = [4]int{invArrayMax, invSubMax, invBufPtrMax, invSampledImageMax}
	if got := sizes(); got != want {
		t.Fatalf("arena sizes after a huge invocation = %v, want the Max sizes %v", got, want)
	}
}

// TestPointerPoolGrows pins the same growth for the Pointer pool, which a
// new invocation (getInterpreter) and a new call of a callee frame reset.
func TestPointerPoolGrows(t *testing.T) {
	interp := &interpreter{ptrPool: make([]Pointer, ptrPoolSize)}
	first := interp.allocPointer(ValUint(1))
	for range ptrPoolSize + 7 {
		interp.allocPointer(Value{})
	}
	if first.Val.AsUint32() != 1 {
		t.Fatal("a heap-fallback Pointer overwrote a pooled one")
	}
	interp.resetPointerPool()
	if len(interp.ptrPool) != ptrPoolSize+8 {
		t.Fatalf("pool size = %d, want %d", len(interp.ptrPool), ptrPoolSize+8)
	}
	n := testing.AllocsPerRun(20, func() {
		interp.resetPointerPool()
		for range ptrPoolSize + 8 {
			interp.allocPointer(Value{})
		}
	})
	if n != 0 {
		t.Fatalf("a run the pool has grown to allocated %.1f times, want 0", n)
	}
	for range 2 * ptrPoolMax {
		interp.allocPointer(Value{})
	}
	interp.resetPointerPool()
	if len(interp.ptrPool) != ptrPoolMax {
		t.Fatalf("pool size = %d, want ptrPoolMax %d", len(interp.ptrPool), ptrPoolMax)
	}
}

// TestInlineSubPointers pins the sub-pointer encoding: an access chain of
// up to subPointerInline indexes into a function variable keeps its path in
// the Value and allocates nothing, however many the invocation takes; a
// longer one goes in a SubPointer. Loads and stores reach the same element
// either way.
func TestInlineSubPointers(t *testing.T) {
	// v: array of 2 structs { a: f32, b: array<array<vec4, 2>, 2> }.
	inner := func(base float32) Value {
		return ValArray([]Value{ValVec4(base, base+1, base+2, base+3), ValVec4(base+4, base+5, base+6, base+7)})
	}
	elem := func(base float32) Value {
		return ValArray([]Value{ValFloat(base), ValArray([]Value{inner(base), inner(base + 10)})})
	}
	parent := &Pointer{Val: ValArray([]Value{elem(0), elem(100)})}

	interp := &interpreter{values: make([]Value, 16)}
	interp.beginInvocation()
	interp.values[1] = ValPointer(parent)
	for i := range uint32(4) {
		interp.values[2+i] = ValUint(i)
	}
	const id0, id1, id2, id3 = 2, 3, 4, 5

	// v[1].b[1][0].z: four indexes, inline.
	sp := interp.accessChain(1, []uint32{id1, id1, id1, id0})
	if sp.Tag != TagSubPointer || sp.subLen == 0 {
		t.Fatalf("a 4-index access chain is not an inline sub-pointer: %+v", sp)
	}
	interp.values[6] = sp
	comp := interp.accessChain(6, []uint32{id2}) // five indexes: a SubPointer
	if comp.subLen != 0 {
		t.Fatal("a 5-index access chain kept its path inline")
	}
	if got := subPointerLoad(comp.subPath()); got.AsFloat32() != 112 {
		t.Fatalf("load of v[1].b[1][0].z = %v, want 112", got.AsFloat32())
	}
	parentPtr, path := comp.subPath()
	interp.subPointerStore(parentPtr, path, ValFloat(-1))
	if got := subPointerLoad(sp.subPath()); got.F != [4]float32{110, 111, -1, 113} {
		t.Fatalf("v[1].b[1][0] after storing z = %v, want [110 111 -1 113]", got.F)
	}
	if got := subPointerLoad(parent, []uint32{0, 0}); got.AsFloat32() != 0 {
		t.Fatalf("store reached v[0].a: %v", got.AsFloat32())
	}

	// AsSubPointer copies an inline path out.
	if s := sp.AsSubPointer(); s.Parent != parent || len(s.Indexes) != 4 || s.Indexes[0] != 1 || s.Indexes[3] != 0 {
		t.Fatalf("AsSubPointer of an inline path = %+v", s)
	}
	// Two inline sub-pointers are equal when parent and path are.
	if !valuesEqual(sp, interp.accessChain(1, []uint32{id1, id1, id1, id0})) {
		t.Fatal("equal inline sub-pointers compare unequal")
	}
	if valuesEqual(sp, interp.accessChain(1, []uint32{id1, id1, id1, id3})) {
		t.Fatal("inline sub-pointers to different elements compare equal")
	}

	// Far more short chains than the arena holds allocate nothing.
	n := testing.AllocsPerRun(10, func() {
		for range 4 * invSubCap {
			_ = interp.accessChain(1, []uint32{id0, id1, id0})
		}
	})
	if n != 0 {
		t.Fatalf("inline access chains allocated %.1f times, want 0", n)
	}
}

// structCopiesWGSL copies structs by value between storage buffers, function
// variables, a uniform block and constants, and updates their members in
// loops long enough to outgrow the arena's first buffers, so the copies take
// arena, grown arena and heap memory in turn.
const structCopiesWGSL = `
struct Inner { v: array<vec4f, 2>, }
struct Particle { pos: vec4f, vel: vec4f, life: f32, id: u32, inner: array<Inner, 2>, }
struct Params { scale: vec4f, k: array<vec4f, 4>, }
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> out: array<vec4f>;

const START = Particle(vec4f(1.0), vec4f(2.0), 3.0, 4u, array<Inner, 2>());

fn bump(p: Particle, n: u32) -> Particle {
    var q = p;
    for (var k = 0u; k < n; k = k + 1u) {
        q.vel = q.vel + params.k[k % 4u];
        q.inner[k % 2u].v[(k / 2u) % 2u].y = q.inner[k % 2u].v[(k / 2u) % 2u].y + 1.0;
    }
    return q;
}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let p = particles[i];
    var a: Particle;
    var b: Particle;
    var c = START;
    a = bump(p, 40u + i);
    a.pos = a.pos * params.scale;
    c.life = c.life + f32(i);
    particles[i] = a;
    out[i * 3u] = vec4f(b.pos.x, b.inner[1].v[1].y, c.life, f32(c.id));
    out[i * 3u + 1u] = vec4f(START.life, p.life, a.inner[0].v[0].y, a.inner[1].v[1].y);
    out[i * 3u + 2u] = params.k[i % 4u];
}
`

// TestStructCopiesThroughTheArena runs structCopiesWGSL and checks every
// result against Go: copies of a struct never reach the value they came from
// (the storage buffer element, the shared zero of a struct type, the START
// constant) and the uniform block every invocation reads is intact after
// the invocations before it filled and outgrew the arena.
func TestStructCopiesThroughTheArena(t *testing.T) {
	spirvBytes, err := naga.Compile(structCopiesWGSL)
	if err != nil {
		t.Fatalf("naga.Compile: %v", err)
	}
	words := make([]uint32, len(spirvBytes)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(spirvBytes[i*4:])
	}
	m, err := ParseModule(words)
	if err != nil {
		t.Fatalf("ParseModule: %v", err)
	}

	const (
		n          = 32
		stride     = 112 // pos 16, vel 16, life 4, id 4, pad 8, inner 2*32 = 112
		innerOff   = 48
		paramsSize = 80
	)
	putF := func(b []byte, off int, f float32) { binary.LittleEndian.PutUint32(b[off:], math.Float32bits(f)) }
	getF := func(b []byte, off int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b[off:])) }
	parts := make([]byte, n*stride)
	for i := range n {
		o := i * stride
		for c := range 4 {
			putF(parts, o+c*4, float32(i+c))
			putF(parts, o+16+c*4, float32(c))
		}
		putF(parts, o+32, float32(10*i))
		binary.LittleEndian.PutUint32(parts[o+36:], uint32(i))
		for k := range 4 { // inner[k/2].v[k%2]
			for c := range 4 {
				putF(parts, o+innerOff+k*16+c*4, float32(100*k+c))
			}
		}
	}
	params := make([]byte, paramsSize)
	scale := [4]float32{2, 3, 4, 5}
	for c := range 4 {
		putF(params, c*4, scale[c])
		for k := range 4 {
			putF(params, 16+k*16+c*4, float32(k+1)*0.25*float32(c+1))
		}
	}
	out := make([]byte, n*3*16)
	orig := append([]byte(nil), parts...)

	ctx := &ExecutionContext{Buffers: map[BindingKey][]byte{
		{Group: 0, Binding: 0}: parts,
		{Group: 0, Binding: 1}: params,
		{Group: 0, Binding: 2}: out,
	}}
	if err := m.DispatchCompute("main", ctx, n/16, 1, 1); err != nil {
		t.Fatalf("DispatchCompute: %v", err)
	}

	param := func(k, c int) float32 { return getF(params, 16+k*16+c*4) }
	for i := range n {
		o := i * stride
		steps := 40 + i
		// a = bump(p, steps); a.pos *= scale.
		for c := range 4 {
			wantPos := getF(orig, o+c*4) * scale[c]
			if got := getF(parts, o+c*4); got != wantPos {
				t.Fatalf("particle %d pos[%d] = %v, want %v", i, c, got, wantPos)
			}
			wantVel := getF(orig, o+16+c*4)
			for k := range steps {
				wantVel += param(k%4, c)
			}
			if got := getF(parts, o+16+c*4); math.Abs(float64(got-wantVel)) > 1e-3 {
				t.Fatalf("particle %d vel[%d] = %v, want %v", i, c, got, wantVel)
			}
		}
		var bumps [4]int // per inner[k%2].v[(k/2)%2]
		for k := range steps {
			bumps[(k%2)*2+(k/2)%2]++
		}
		for k := range 4 {
			want := getF(orig, o+innerOff+k*16+4) + float32(bumps[k])
			if got := getF(parts, o+innerOff+k*16+4); got != want {
				t.Fatalf("particle %d inner %d .y = %v, want %v", i, k, got, want)
			}
		}

		row := func(r, c int) float32 { return getF(out, (i*3+r)*16+c*4) }
		// b stays the shared zero; c is START with its life changed.
		if got := [4]float32{row(0, 0), row(0, 1), row(0, 2), row(0, 3)}; got != [4]float32{0, 0, 3 + float32(i), 4} {
			t.Fatalf("invocation %d: zero/const copies = %v, want [0 0 %v 4]", i, got, 3+float32(i))
		}
		// START itself unchanged; p is the element as loaded, before the
		// write-back; a's inner members as bumped.
		want1 := [4]float32{3, getF(orig, o+32), getF(orig, o+innerOff+4) + float32(bumps[0]), getF(orig, o+innerOff+3*16+4) + float32(bumps[3])}
		if got := [4]float32{row(1, 0), row(1, 1), row(1, 2), row(1, 3)}; got != want1 {
			t.Fatalf("invocation %d: copies = %v, want %v", i, got, want1)
		}
		for c := range 4 {
			if got := row(2, c); got != param(i%4, c) {
				t.Fatalf("invocation %d: params.k[%d][%d] = %v, want %v", i, i%4, c, got, param(i%4, c))
			}
		}
	}
}

// TestResolvedUniformsLiveOnTheHeap pins that a uniform block read once per
// context (resourceValues) does not take its backing from the arena of the
// invocation that happened to read it first: the values outlive it, and the
// arena is reused by the next invocation.
func TestResolvedUniformsLiveOnTheHeap(t *testing.T) {
	spirvBytes, err := naga.Compile(structCopiesWGSL)
	if err != nil {
		t.Fatalf("naga.Compile: %v", err)
	}
	words := make([]uint32, len(spirvBytes)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(spirvBytes[i*4:])
	}
	m, err := ParseModule(words)
	if err != nil {
		t.Fatalf("ParseModule: %v", err)
	}
	interp := m.getInterpreter()
	interp.beginInvocation()
	interp.ctx = &ExecutionContext{Buffers: map[BindingKey][]byte{{Group: 0, Binding: 1}: make([]byte, 80)}}
	arena := interp.inv.arrays
	inArena := func(v Value) bool {
		for i := range arena {
			if v.Ref == unsafe.Pointer(&arena[i]) {
				return true
			}
		}
		return false
	}
	found := false
	for _, v := range interp.resourceValues(m.prepared()) {
		if v.Tag != TagArray {
			continue
		}
		found = true
		if inArena(v) {
			t.Fatal("a resolved uniform block points into the invocation arena")
		}
		for _, member := range v.AsArray() {
			if member.Tag == TagArray && inArena(member) {
				t.Fatal("a member of a resolved uniform block points into the invocation arena")
			}
		}
	}
	if !found {
		t.Fatal("no uniform block resolved")
	}
	if interp.inv != &interp.ownInv {
		t.Fatal("resourceValues did not restore the invocation arena")
	}
}
