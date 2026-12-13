# Vulkan triangle

This Windows test renders a red triangle on a blue background. It exercises Vulkan initialization, the swapchain, frame presentation and cleanup.

On 64-bit Windows 10 or later, install Go 1.25+ and a Vulkan 1.2+ driver. Run from the repository root.

```sh
go run ./cmd/vulkan-triangle
```

Resize the 800×600 window while watching the console frame rate. The main thread handles Win32 events while the render thread rebuilds the swapchain. Press Esc or close the window to exit.

If startup fails, check that Windows can load `vulkan-1.dll` and review the first failed step in the console.
