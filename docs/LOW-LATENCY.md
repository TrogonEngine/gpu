# Low latency frames

With `FeatureLowLatency` the driver decides when a surface begins each frame. This is NVIDIA Reflex, through `VK_NV_low_latency2`.

## Why

When the GPU needs longer for a frame than the CPU, the application runs ahead and its frames wait in the queue. Each of them has read its input before the wait. The mode moves the wait to the front: the application sleeps, then reads its input, and the GPU is free soon after the frame arrives.

## Use

```go
surface.SetLatencyMode(wgpu.LatencyMode{LowLatency: true})

for running {
	frame, _ := surface.BeginLatencyFrame() // sleeps
	surface.MarkLatency(wgpu.LatencySimulationStart)
	surface.MarkLatency(wgpu.LatencyInputSample)
	readInput()
	simulate()
	surface.MarkLatency(wgpu.LatencySimulationEnd)

	surface.MarkLatency(wgpu.LatencyRenderStart)
	draw() // GetCurrentTexture, Submit
	surface.MarkLatency(wgpu.LatencyRenderEnd)
	surface.Present(texture)
}
```

- `BeginLatencyFrame` goes before anything that depends on input, once per present.
- `Present` sets its own two markers.
- The driver gives a submission to the frame whose present comes next, so make one frame at a time.
- `SetLatencyMode` can replace the swapchain. Call it between two frames.
- `MinInterval` limits the frame rate without a queue. Do not add another frame limiter.
- `Boost` keeps the clocks of the GPU high, for frames that wait for the CPU.

## Pictures between two frames

A generated picture is no frame: it answers no input. Put it between `LatencyExtraStart` and `LatencyExtraEnd`, from `GetCurrentTexture` to `Present`, and the driver leaves it out.

The frame after it should appear half a frame later. `Surface.SealTexture` says that its texture is finished, so that another goroutine can present it at that moment while this one submits the next frame. Without the seal, `Present` waits for those submissions too. Join the goroutine before the next call on the surface.

## Measure

`LatencyMode{Track: true}` numbers the frames and changes nothing else, for a comparison. `Surface.LatencyReport` returns the times of one finished frame, and `LatencyReport.Latency` the part from the input to the end of the GPU work. What the display adds is not in it.

The driver finds the end of a frame late when the GPU then has nothing to do: it reports the beginning of the next frame. So `LatencyReport` is right while the GPU limits the frame rate, which is when the mode helps, and too long under `MinInterval`.

`TestLowLatencyPacing` (tag `integration`, needs an X11 display) also watches the submissions finish. On an RTX 3070 Ti with frames of 4.4 ms, the picture followed its input after 17.3 ms without the mode and after 6.6 ms with it, at the same frame rate.

## Limits

- Only Vulkan offers the feature, on NVIDIA drivers with version 2 or later of the extension. On DirectX 12 and Metal `Adapter.Features` does not list it.
- When the driver does not answer within half a second, `BeginLatencyFrame` returns an error and the surface stops waiting until its mode or configuration changes.
