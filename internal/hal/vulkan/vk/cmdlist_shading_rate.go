//go:build !(js && wasm)

package vk

import "unsafe"

// shadingRate is what vkCmdSetFragmentShadingRateKHR points to: two words of
// a record, one for each pointer.
type shadingRate struct {
	size      Extent2D
	combiners [2]FragmentShadingRateCombinerOpKHR
}

// SetFragmentShadingRate calls or records vkCmdSetFragmentShadingRateKHR. The
// device must have enabled VK_KHR_fragment_shading_rate.
func (l *CmdList) SetFragmentShadingRate(cb CommandBuffer, size Extent2D, combiners [2]FragmentShadingRateCombinerOpKHR) {
	if !l.hold {
		if l.cmds.cmdSetFragmentShadingRateKHR == nil {
			return
		}
		// The generated wrapper takes the array by value and passes its
		// address, which allocates it.
		l.direct.rate = shadingRate{size, combiners}
		s, o := unsafe.Pointer(&l.direct.rate.size), unsafe.Pointer(&l.direct.rate.combiners)
		args := [3]unsafe.Pointer{unsafe.Pointer(&cb), unsafe.Pointer(&s), unsafe.Pointer(&o)}
		_ = ffiCall(&SigVoidHandlePtrPtr, l.cmds.cmdSetFragmentShadingRateKHR, nil, args[:])
		return
	}
	_, data := l.record(opSetFragmentShadingRate, cb, wordsOf[shadingRate]())
	*at[shadingRate](data, 0) = shadingRate{size, combiners}
}
