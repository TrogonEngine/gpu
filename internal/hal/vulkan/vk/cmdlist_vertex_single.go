//go:build !(js && wasm) && !trogon_vertex_pairs

package vk

// Pairing reduces driver calls but regressed loaded frame times on Harbor.
// Use -tags=trogon_vertex_pairs for explicit performance comparisons.
const pairVertexBindings = false
