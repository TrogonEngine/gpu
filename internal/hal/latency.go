package hal

import "time"

// LatencyMode is the public LatencyMode, whose comments describe it.
type LatencyMode struct {
	Track       bool
	LowLatency  bool
	Boost       bool
	MinInterval time.Duration
}

// Active reports whether the frames of a surface in this mode are numbered.
func (m LatencyMode) Active() bool { return m != LatencyMode{} }

// LatencyMarker is a moment in a frame. The values are those of
// VkLatencyMarkerNV.
type LatencyMarker uint8

const (
	LatencySimulationStart LatencyMarker = iota
	LatencySimulationEnd
	LatencyRenderStart
	LatencyRenderEnd
	latencyPresentStart // set by Present
	latencyPresentEnd   // set by Present
	LatencyInputSample
	LatencyFlash
	latencyOtherRenderStart
	latencyOtherRenderEnd
	LatencyExtraStart
	LatencyExtraEnd
	latencyMarkers
)

// Valid reports whether an application may set the marker.
func (m LatencyMarker) Valid() bool {
	switch m {
	case latencyPresentStart, latencyPresentEnd, latencyOtherRenderStart, latencyOtherRenderEnd:
		return false
	}
	return m < latencyMarkers
}

// LatencyReport is the public LatencyReport, whose comments describe it.
type LatencyReport struct {
	Frame                          uint64
	InputSample                    time.Duration
	SimulationStart, SimulationEnd time.Duration
	RenderStart, RenderEnd         time.Duration
	PresentStart, PresentEnd       time.Duration
	DriverStart, DriverEnd         time.Duration
	QueueStart, QueueEnd           time.Duration
	GPUStart, GPUEnd               time.Duration
}

// LatencySurface is a Surface that can pace its frames to the driver, on a
// device opened with nativefeature.LowLatency. Its methods may be called while
// another goroutine presents.
type LatencySurface interface {
	// SetLatencyMode keeps mode for every swapchain of the surface. It may
	// replace the current one, so no texture may be acquired.
	SetLatencyMode(mode LatencyMode) error
	// BeginLatencyFrame waits until the driver wants the next frame begun and
	// returns its number. When the last frame has acquired no texture yet it
	// returns that one again, without waiting.
	BeginLatencyFrame() (uint64, error)
	// MarkLatency records a Valid marker for the current frame.
	MarkLatency(marker LatencyMarker)
	// LatencyReport returns the oldest report of a frame after the given one.
	LatencyReport(after uint64) (LatencyReport, bool)
}

// SealingSurface is a Surface whose acquired texture can be taken out of the
// submissions that follow.
type SealingSurface interface {
	SealTexture()
}
