//go:build !(js && wasm)

package software

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
)

// funcCallsWGSL computes fractal value noise through small helper
// functions: each invocation makes a few dozen calls, the shape of a
// procedural compute shader. Helpers are called from more than one site and
// declare function-local variables, which start at zero on every call.
const funcCallsWGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

fn hash(p: vec2f) -> f32 {
    var h = dot(p, vec2f(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

fn smooth01(t: f32) -> f32 {
    return t * t * (3.0 - 2.0 * t);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let a = hash(i);
    let b = hash(i + vec2f(1.0, 0.0));
    let c = hash(i + vec2f(0.0, 1.0));
    let d = hash(i + vec2f(1.0, 1.0));
    let u = smooth01(f.x);
    let v = smooth01(f.y);
    return mix(mix(a, b, u), mix(c, d, u), v);
}

fn fbm(p: vec2f) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    for (var o = 0u; o < 4u; o = o + 1u) {
        sum = sum + amp * noise(q);
        q = q * 2.0;
        amp = amp * 0.5;
    }
    return sum;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2f(f32(gid.x % 32u), f32(gid.x / 32u)) * 0.37;
    data[gid.x] = fbm(p) + fbm(p + vec2f(5.2, 1.3));
}
`

// intLoopWGSL runs a loop of scalar integer and float arithmetic, compares
// and branches per invocation: the time is the interpreter's dispatch of
// plain scalar instructions.
const intLoopWGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var h = gid.x * 2654435761u;
    var acc = 0u;
    var f = f32(gid.x);
    for (var k = 0u; k < 64u; k = k + 1u) {
        h = (h ^ (h >> 15u)) * 2246822519u + k;
        if ((h & 1u) == 0u) {
            acc = acc + (h >> 3u);
        } else {
            acc = acc - k;
        }
        f = f * 0.5 + f32(k) - 1.0;
    }
    data[gid.x] = acc + u32(f);
}
`

// smallKernelWGSL is a light kernel: a few instructions per invocation, so
// the per-invocation fixed costs of a dispatch show.
const smallKernelWGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    data[gid.x] = data[gid.x] * 0.5 + 1.0;
}
`

// benchComputeWGSL benchmarks a frame of passes dispatches of groups
// workgroups of wgsl's "main" (workgroup size 64) over a storage buffer of
// 64*groups words, which the frame first fills with WriteBuffer.
func benchComputeWGSL(b *testing.B, label, wgsl string, groups uint32, passes int) {
	backend := NewBackend()
	instance, _ := backend.CreateInstance(&hal.InstanceDescriptor{})
	defer instance.Destroy()
	adapters := instance.EnumerateAdapters(nil)
	openDev, _ := adapters[0].Adapter.Open(0, gputypes.DefaultLimits())
	defer openDev.Device.Destroy()
	dev := openDev.Device.(*Device)

	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Label: label, Source: hal.ShaderSource{WGSL: wgsl}})
	if err != nil {
		b.Fatalf("CreateShaderModule: %v", err)
	}
	pipeline, err := dev.CreateComputePipeline(&hal.ComputePipelineDescriptor{
		Label:   label,
		Compute: hal.ComputeState{Module: sm, EntryPoint: "main"},
	})
	if err != nil {
		b.Fatalf("CreateComputePipeline: %v", err)
	}
	size := uint64(64 * groups * 4)
	buf, err := dev.CreateBuffer(&hal.BufferDescriptor{Label: label, Size: size, Usage: gputypes.BufferUsageStorage})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	bg, err := dev.CreateBindGroup(&hal.BindGroupDescriptor{
		Label:   label,
		Entries: []gputypes.BindGroupEntry{{Binding: 0, Resource: gputypes.BufferBinding{Buffer: buf.NativeHandle(), Size: size}}},
	})
	if err != nil {
		b.Fatalf("CreateBindGroup: %v", err)
	}

	init := make([]byte, size)
	for i := range init {
		init[i] = byte(i)
	}
	queue := &Queue{}

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if err := queue.WriteBuffer(buf, 0, init); err != nil {
			b.Fatalf("WriteBuffer: %v", err)
		}
		enc, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{Label: label})
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		for range passes {
			pass := enc.BeginComputePass(&hal.ComputePassDescriptor{Label: label})
			pass.SetPipeline(pipeline)
			pass.SetBindGroup(0, bg, nil)
			pass.Dispatch(groups, 1, 1)
			pass.End()
		}
		submit(b, enc)
	}
}

// BenchmarkComputeFunctionCalls runs one dispatch of 16 workgroups of 64
// invocations of funcCallsWGSL (about 50 helper calls per invocation).
func BenchmarkComputeFunctionCalls(b *testing.B) {
	benchComputeWGSL(b, "funcs", funcCallsWGSL, 16, 1)
}

// BenchmarkComputeIntLoop runs one dispatch of 16 workgroups of 64
// invocations of intLoopWGSL (a 64-iteration scalar loop per invocation).
func BenchmarkComputeIntLoop(b *testing.B) {
	benchComputeWGSL(b, "intloop", intLoopWGSL, 16, 1)
}

// BenchmarkComputeSmallKernel runs a frame of WriteBuffer and 10 dispatches
// of 16 workgroups of 64 invocations of smallKernelWGSL.
func BenchmarkComputeSmallKernel(b *testing.B) {
	benchComputeWGSL(b, "small", smallKernelWGSL, 16, 10)
}
