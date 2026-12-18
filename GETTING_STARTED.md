# Trogon GPU

A WebGPU API in Go, without cgo. It runs on Vulkan, Metal, DirectX 12, OpenGL ES and a software renderer, and in the browser.

[Documentation](https://trogonengine.github.io/docs/gpu/) · [All modules](https://trogonengine.github.io/docs/#modules) · Fork of [gogpu/wgpu](https://github.com/gogpu/wgpu)

## Install

**Requirements:** Go 1.25 or newer

```sh
go get github.com/trogonengine/gpu@main
```

The package name is `wgpu`.

## Render a triangle

```sh
go run ./examples/triangle-headless triangle.png
```

The [headless example](examples/triangle-headless) writes a PNG without opening a window.

## Choose a backend

Set `InstanceDescriptor.Backends` to restrict which adapters are used. Build with `GOOS=js GOARCH=wasm` for browser WebGPU. This fork does not support upstream's `-tags rust` backend: its bindings use upstream goffi, which cannot link next to the TrogonEngine one.

## Native GPU roadmap

We plan to expose more of the [native backends](internal/hal) through the GPU API. [platform](https://github.com/TrogonEngine/platform) currently creates the window device and manages presentation.

1. Start with Vulkan. Report hardware limits and enabled features separately. Reuse multi-draw indirect on supported devices.
2. Give the renderer explicit control over memory, queues and synchronization. Make [hardware ray queries](docs/RAY-TRACING.md) optional. Add bindless resources, asynchronous compute and mesh shaders where supported.
3. Run the [readback tests](internal/hal/allbackends/readback_corpus_test.go) with Vulkan validation enabled. Compare [Waterworks](https://github.com/TrogonEngine/waterworks) images and frame times before porting the API to Direct3D 12 and Metal.

Keep the software renderer for tests and WebGPU as an optional browser target.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Compute shaders](docs/COMPUTE-SHADERS.md) and [compute backends](docs/COMPUTE-BACKENDS.md)
- [Surface targets](docs/SURFACE-TARGETS.md)
- [Ray tracing](docs/RAY-TRACING.md)
- [Android](docs/ANDROID.md)
- [Validation testing](docs/VALIDATION-TESTING.md)
- [Examples](examples)

## License

[MIT](LICENSE) · Andrey Kolkov and GoGPU contributors. The design follows [gfx-rs/wgpu](https://github.com/gfx-rs/wgpu).
