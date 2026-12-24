# Async compute

A graphics card can run compute work while it draws, because drawing leaves parts of it idle. With `FeatureAsyncCompute` a device has a second queue for that.

```go
particles, err := device.CreateBuffer(&wgpu.BufferDescriptor{
	Size: size, Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageVertex,
	AsyncCompute: true, // both queues may use it
})
enc, err := device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{AsyncCompute: true})
// record compute passes
commands, err := enc.Finish()
_, err = device.AsyncQueue().Submit(commands)
```

## Rules

- The queue takes commands from encoders made with `AsyncCompute`, and only those. They hold compute passes with direct dispatches and buffer copies.
- Every buffer they use needs `AsyncCompute` in its descriptor. Textures and ray scenes belong to the first queue.
- A buffer for both queues cannot be mapped. Write it with `WriteBuffer` on the queue that uses it next, and copy it to another buffer to read it.
- `Device.AsyncQueue` is nil without the feature.

## Order

The two queues run in the order of the calls wherever they share a buffer, and side by side where they do not. A submission that uses a buffer waits on the GPU for the last submission of the other queue that used it. Two readers wait too, so that the rule stays simple. Query sets follow the same rule, so one queue can resolve the timestamps of the other.

Each queue counts its own submissions. `Device.WaitSubmission` takes the indices of the first queue only. For the second one, compare `AsyncQueue().Poll()` with the index, or call `Device.WaitIdle`, which waits for both.

To gain from the queue, keep the buffers of the two apart within a frame. For example, simulate into one buffer while the frame draws another, and swap them for the next frame.

## Backends

Only Vulkan offers the feature, on cards with a queue family for compute without graphics. Buffers for both queues use concurrent sharing (Vulkan 1.3, section 12.8), so no queue family ownership transfer is needed. The submissions wait for each other with timeline semaphores.

## What it gains

It depends on what the frame leaves idle. On an RTX 3070 Ti, two compute jobs of equal length that both keep the arithmetic units busy took 2.93 ms on one queue and 2.82 ms on two. Work helps when the frame is held up by something else, such as shadow maps or memory. Measure before you use it.
