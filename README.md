# wgpu

TrogonEngine uses this fork of [gogpu/wgpu](https://github.com/gogpu/wgpu) to run render and compute pipelines through a single Go WebGPU API. It supports Vulkan, Metal, DirectX 12, OpenGL ES and a software renderer.

## Render a triangle

With Go 1.25 or later, run the [headless example](examples/triangle-headless) from the repository root. It writes a PNG without opening a window.

```sh
go run ./examples/triangle-headless triangle.png
```

## Use the fork

Keep the import `github.com/gogpu/wgpu`. Copy the versioned replacements for wgpu, goffi and the shader fork (`github.com/gogpu/naga`) from the [Trogon SDK](https://github.com/TrogonEngine/trogon/blob/main/go.mod) into your application's `go.mod`. Go ignores replacements in dependencies.

The default build uses pure Go. Set `InstanceDescriptor.Backends` to restrict adapter selection. Build with `-tags rust` for wgpu-native or `GOOS=js GOARCH=wasm` for browser WebGPU.

[Compute shaders](docs/COMPUTE-SHADERS.md) · [Surface targets](docs/SURFACE-TARGETS.md) · [Architecture](docs/ARCHITECTURE.md) · [Examples](examples)

[MIT license](LICENSE) · Andrey Kolkov and GoGPU contributors. The design follows [gfx-rs/wgpu](https://github.com/gfx-rs/wgpu).
