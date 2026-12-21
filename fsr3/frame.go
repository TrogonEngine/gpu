// Package fsr3 owns the optional native FidelityFX bridge ABI.
package fsr3

// Frame has the layout of Frame in the renderer’s tools/fsr3/provider.cpp. State is an
// opaque native context. The bridge borrows the other handles for one call.
type Frame struct {
	State, GPU, Device, Command                         uint64
	Images                                              [5]uint64
	Index, Completed                                    uint64
	Width, Height, OutWidth, OutHeight, Reset, Generate uint32
	JitterX, JitterY, NearZ, FarZ, FOV, Elapsed         float32
	Eye, Up, Right, Forward                             [3]float32
}
