//go:build js && wasm

package browser

import "syscall/js"

// ComputePassEncoder wraps a browser GPUComputePassEncoder.
type ComputePassEncoder struct {
	ref_ js.Value
}

// NewComputePassEncoder keeps just the receiver. Binding every method on a
// short-lived encoder would retain JS functions until the next Go GC.
func NewComputePassEncoder(ref js.Value) *ComputePassEncoder {
	return &ComputePassEncoder{ref_: ref}
}

// SetPipeline sets the active compute pipeline.
func (p *ComputePassEncoder) SetPipeline(pipeline js.Value) {
	p.ref_.Call("setPipeline", pipeline)
}

// SetBindGroup sets a bind group at the given index.
//
// When dynamicOffsets is non-empty, the offsets are passed as a Uint32Array,
// matching Rust wgpu's set_bind_group_with_u32_slice_and_f64_and_dynamic_offsets_data_length.
func (p *ComputePassEncoder) SetBindGroup(index uint32, group js.Value, dynamicOffsets []uint32) {
	if len(dynamicOffsets) == 0 {
		p.ref_.Call("setBindGroup", index, group)
		return
	}
	jsArray := js.Global().Get("Uint32Array").New(len(dynamicOffsets))
	for i, offset := range dynamicOffsets {
		jsArray.SetIndex(i, js.ValueOf(offset))
	}
	p.ref_.Call("setBindGroup", index, group, jsArray, 0, len(dynamicOffsets))
}

// DispatchWorkgroups dispatches compute work.
// Matches Rust: dispatch_workgroups_with_workgroup_count_y_and_workgroup_count_z.
func (p *ComputePassEncoder) DispatchWorkgroups(x, y, z uint32) {
	p.ref_.Call("dispatchWorkgroups", x, y, z)
}

// DispatchIndirect dispatches compute work with GPU-generated parameters
// from an indirect buffer.
func (p *ComputePassEncoder) DispatchIndirect(buffer js.Value, offset uint64) {
	p.ref_.Call("dispatchWorkgroupsIndirect", buffer, float64(offset))
}

// End ends the compute pass.
func (p *ComputePassEncoder) End() {
	p.ref_.Call("end")
}

// Ref returns the underlying GPUComputePassEncoder js.Value.
func (p *ComputePassEncoder) Ref() js.Value {
	return p.ref_
}
