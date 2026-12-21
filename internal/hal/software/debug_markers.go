//go:build !(js && wasm)

package software

// The software backend has no GPU debugger to show debug groups to, and no
// query sets (Device.CreateQuerySet), so a pass never has an occlusion query
// set: the debug markers and the occlusion query methods do nothing.

// BeginDebugMarker does nothing: there is no debugger to label commands for.
func (c *CommandEncoder) BeginDebugMarker(string) {}

// EndDebugMarker does nothing.
func (c *CommandEncoder) EndDebugMarker() {}

// InsertDebugMarker does nothing.
func (c *CommandEncoder) InsertDebugMarker(string) {}

// BeginDebugMarker does nothing: there is no debugger to label commands for.
func (r *RenderPassEncoder) BeginDebugMarker(string) {}

// EndDebugMarker does nothing.
func (r *RenderPassEncoder) EndDebugMarker() {}

// InsertDebugMarker does nothing.
func (r *RenderPassEncoder) InsertDebugMarker(string) {}

// BeginOcclusionQuery does nothing: the backend creates no query sets, so
// core never begins an occlusion query on it.
func (r *RenderPassEncoder) BeginOcclusionQuery(uint32) {}

// EndOcclusionQuery does nothing.
func (r *RenderPassEncoder) EndOcclusionQuery(uint32) {}

// BeginDebugMarker does nothing: there is no debugger to label commands for.
func (c *ComputePassEncoder) BeginDebugMarker(string) {}

// EndDebugMarker does nothing.
func (c *ComputePassEncoder) EndDebugMarker() {}

// InsertDebugMarker does nothing.
func (c *ComputePassEncoder) InsertDebugMarker(string) {}
