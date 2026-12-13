# gpu

TrogonEngine uses this fork of [gogpu/wgpu](https://github.com/gogpu/wgpu) to run render and compute pipelines through a single Go WebGPU API. It supports Vulkan, Metal, DirectX 12, OpenGL ES and a software renderer.

## Render a triangle

With Go 1.25 or later, run the [headless example](examples/triangle-headless) from the repository root. It writes a PNG without opening a window.

```sh
go run ./examples/triangle-headless triangle.png
```

## Use the fork

Keep the import `github.com/gogpu/wgpu`. Copy the versioned replacements for gpu, goffi and shader from the [Trogon SDK](https://github.com/TrogonEngine/trogon/blob/main/go.mod) into your application's `go.mod`. Go ignores replacements in dependencies.

The default build uses pure Go. Set `InstanceDescriptor.Backends` to restrict adapter selection. Build with `-tags rust` for wgpu-native or `GOOS=js GOARCH=wasm` for browser WebGPU.

## Native GPU roadmap

We plan to expose more of the [native backends](internal/hal) through the GPU API. [platform](https://github.com/TrogonEngine/platform) currently creates the window device and manages presentation.

1. Start with Vulkan. Report hardware limits and enabled features separately. Reuse multi-draw indirect on supported devices.
2. Give the renderer explicit control over memory, queues and synchronization. Make [hardware ray queries](docs/RAY-TRACING.md) optional. Add bindless resources, asynchronous compute and mesh shaders where supported.
3. Run the [readback tests](internal/hal/allbackends/readback_corpus_test.go) with Vulkan validation enabled. Compare [Waterworks](https://github.com/TrogonEngine/waterworks) images and frame times before porting the API to Direct3D 12 and Metal.

Keep the software renderer for tests and WebGPU as an optional browser target.

[Compute shaders](docs/COMPUTE-SHADERS.md) · [Surface targets](docs/SURFACE-TARGETS.md) · [Architecture](docs/ARCHITECTURE.md) · [Examples](examples)

[MIT license](LICENSE) · Andrey Kolkov and GoGPU contributors. The design follows [gfx-rs/wgpu](https://github.com/gfx-rs/wgpu).
