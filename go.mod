module github.com/gogpu/wgpu

go 1.25.0

require (
	github.com/go-webgpu/goffi v0.6.8
	github.com/go-webgpu/webgpu v0.6.0
	github.com/gogpu/gpucontext v0.32.1
	github.com/gogpu/gputypes v0.9.2
	github.com/gogpu/naga v0.22.8
	golang.org/x/sys v0.47.0
)

// Use the TrogonEngine forks at these versions so workspace checkouts still take precedence.
replace (
	github.com/go-webgpu/goffi v0.6.8 => github.com/trogonengine/goffi v0.6.9-0.20261214042732-b20c249ebb35
	github.com/gogpu/naga v0.22.8 => github.com/trogonengine/shader v0.22.9-0.20261214023147-7d50e350bfcd
)
