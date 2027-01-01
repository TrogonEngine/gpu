# Trogon GPU

Use WebGPU in Go on desktop, mobile and the web, with a software renderer for headless tests.

**Requirements:** Go 1.25 or newer

Native builds require [Trogon Go](https://github.com/TrogonEngine/trogon-go/tree/236ccc7ed9e2e141f4d59c4b33043469541f84d8/trogon) for `runtime/native`. Run `./trogon/build.bash` in the fork, then use its `trogon/go` launcher with `GOWORK=off` in this module. The launcher disables cgo.

Windows 386 registers DX12, GLES and software. The Vulkan binding requires a 64-bit native ABI.

[Get started](GETTING_STARTED.md#install)
