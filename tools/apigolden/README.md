# wgpu API snapshots

`apigolden` records exported declarations from `wgpu`, `hal` and `wgputest`. It covers Windows amd64 with the native and Rust backends, plus browser WebAssembly. Struct tags and runtime error identity need separate checks.

With Go 1.26 or later, regenerate and compare the [snapshots](testdata) from the repository root.

```sh
GOWORK=off go -C tools run ./apigolden -out apigolden/testdata/api_windows.txt
GOWORK=off go -C tools run ./apigolden -tags rust -out apigolden/testdata/api_rust.txt
GOWORK=off go -C tools run ./apigolden -goos js -goarch wasm -out apigolden/testdata/api_wasm.txt
git diff --exit-code -- tools/apigolden/testdata
```

Expect an empty diff unless you changed the API. The generator rejects unknown configurations and incomplete loads. Review any change to the minimum package or identifier counts in [main.go](main.go).

Run `GOWORK=off go -C tools test ./apigolden` to test the formatter.
