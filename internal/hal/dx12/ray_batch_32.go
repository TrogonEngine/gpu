//go:build windows && !amd64 && !arm64

package dx12

// Root descriptors require the 64-bit GPU address calling convention.
type closestHitPipeline struct{}

func (*closestHitPipeline) destroy() {}
