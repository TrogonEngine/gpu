package wgpu

import "time"

// LatencyMode says how a surface paces its frames. It needs FeatureLowLatency.
// The zero value leaves the frames alone.
//
// Without a mode, an application whose frames the GPU cannot finish in time
// runs ahead of it, and each frame waits in the queue with input that gets
// older. With LowLatency the driver holds back the beginning of the frame
// instead, for as long as the frame would have waited.
type LatencyMode struct {
	// Track numbers the frames and reports their times, and changes nothing
	// else. The other fields imply it.
	Track bool
	// LowLatency lets the driver choose when each frame begins.
	LowLatency bool
	// Boost asks the GPU to stay at a high clock. It lowers the latency of
	// frames that wait for the CPU, and uses more power.
	Boost bool
	// MinInterval is the least time between two frames, as a frame rate limit
	// that does not add latency. Zero sets no limit.
	MinInterval time.Duration
}

// LatencyMarker is a moment in a frame, for Surface.MarkLatency.
type LatencyMarker uint8

// The markers in the order of a frame. Present sets its own.
const (
	LatencySimulationStart LatencyMarker = 0
	// LatencyInputSample is where the application reads its input.
	LatencyInputSample   LatencyMarker = 6
	LatencySimulationEnd LatencyMarker = 1
	// LatencyRenderStart is before the first submission of the frame and
	// LatencyRenderEnd after the last one.
	LatencyRenderStart LatencyMarker = 2
	LatencyRenderEnd   LatencyMarker = 3
	// LatencyFlash marks a frame that answers a mouse click, for a tool that
	// watches the screen to measure latency.
	LatencyFlash LatencyMarker = 7
	// LatencyExtraStart and LatencyExtraEnd surround a picture that is not a
	// frame of its own, from GetCurrentTexture to Present, such as one
	// generated between two frames.
	LatencyExtraStart LatencyMarker = 10
	LatencyExtraEnd   LatencyMarker = 11
)

// LatencyReport is when each part of a frame happened, all on one clock whose
// beginning is unknown: only differences mean something. A marker that was not
// set is zero.
type LatencyReport struct {
	// Frame is the number that BeginLatencyFrame returned.
	Frame                          uint64
	InputSample                    time.Duration
	SimulationStart, SimulationEnd time.Duration
	RenderStart, RenderEnd         time.Duration
	PresentStart, PresentEnd       time.Duration
	// DriverStart and DriverEnd surround the work of the driver on the
	// submissions of the frame, and QueueStart and QueueEnd their time in the
	// queue of the operating system.
	DriverStart, DriverEnd time.Duration
	QueueStart, QueueEnd   time.Duration
	// GPUEnd is too late when the GPU then waits for the next frame, as it does
	// under a frame rate limit: the driver reports the beginning of that one.
	GPUStart, GPUEnd time.Duration
}

// Latency is the time from the beginning of the frame until the GPU finished
// it. The display adds its own time after that.
func (r LatencyReport) Latency() time.Duration {
	start := r.InputSample
	if start == 0 {
		start = r.SimulationStart
	}
	return r.GPUEnd - start
}
