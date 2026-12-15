//go:build !(js && wasm)

package shader

import "testing"

// TestCallFreshLocalsPerCall: helpers called many times, from several call
// sites and from other helpers, run in their caller's frame over its values;
// their Function variables still start from zero (or their initializer) at
// every call, and a pointer argument reaches the caller's variable.
func TestCallFreshLocalsPerCall(t *testing.T) {
	m := compileNaga(t, `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

fn accum(n: u32, seed: u32) -> u32 {
    var acc: u32;
    var arr: array<u32, 4>;
    for (var i = 0u; i < n; i = i + 1u) {
        acc = acc + seed * (i + 1u);
        arr[i % 4u] = arr[i % 4u] + i;
    }
    return acc + arr[0] + arr[1] * 3u + arr[2] * 5u + arr[3] * 7u;
}

fn bump(p: ptr<function, u32>, by: u32) {
    var local = by;
    local = local * 2u;
    *p = *p + local;
}

fn pick(a: u32, b: u32, c: bool) -> u32 {
    var r = a;
    if (c) { r = b; }
    return r;
}

fn twice(x: u32) -> u32 {
    return accum(x % 7u, x) + accum((x + 3u) % 5u, x + 1u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var total = 0u;
    for (var k = 0u; k < 5u; k = k + 1u) {
        total = total + accum(k + gid.x % 3u, gid.x + k);
        bump(&total, k);
        total = total + pick(k, gid.x, (gid.x + k) % 2u == 0u);
    }
    out[gid.x] = total + twice(gid.x) + twice(gid.x + 1u);
}
`)
	accum := func(n, seed uint32) uint32 {
		var acc uint32
		var arr [4]uint32
		for i := range n {
			acc += seed * (i + 1)
			arr[i%4] += i
		}
		return acc + arr[0] + arr[1]*3 + arr[2]*5 + arr[3]*7
	}
	twice := func(x uint32) uint32 { return accum(x%7, x) + accum((x+3)%5, x+1) }

	out := make([]uint32, 128)
	dispatchWords(t, m, [3]uint32{2, 1, 1}, out)
	want := make([]uint32, len(out))
	for g := range uint32(len(out)) {
		var total uint32
		for k := range uint32(5) {
			total += accum(k+g%3, g+k)
			total += 2 * k
			if (g+k)%2 == 0 {
				total += g
			} else {
				total += k
			}
		}
		want[g] = total + twice(g) + twice(g+1)
	}
	checkWords(t, "out", out, want)
}

// TestCallBarrierHelperTwice: a helper that waits at a workgroup barrier is
// called twice, so its frame is suspended, resumed and reused.
func TestCallBarrierHelperTwice(t *testing.T) {
	const n = 32
	m := compileNaga(t, `
var<workgroup> wg: array<u32, 32>;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
fn exchange(i: u32, v: u32) -> u32 {
    var scratch: u32;
    scratch = scratch + v;
    wg[i] = scratch;
    workgroupBarrier();
    let r = wg[31u - i];
    workgroupBarrier();
    return r;
}
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) i: u32) {
    let a = exchange(i, i + 1u);
    let b = exchange(i, a * 10u);
    out[i] = b;
}
`)
	out := make([]uint32, n)
	dispatchWords(t, m, [3]uint32{1, 1, 1}, out)
	for i := range uint32(n) {
		// a = (31-i)+1; b = a of invocation 31-i, times 10 = (i+1)*10.
		if want := (i + 1) * 10; out[i] != want {
			t.Errorf("out[%d] = %d, want %d", i, out[i], want)
		}
	}
}
