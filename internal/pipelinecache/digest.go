// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

package pipelinecache

import "hash/maphash"

var digestSeed = maphash.MakeSeed()

// Digest identifies the contents of a cache blob without keeping the blob in
// memory. It is only meaningful within the process that computed it. The zero
// Digest stands for no contents.
type Digest struct {
	size int
	sum  uint64
}

// DigestOf returns the digest of data.
func DigestOf(data []byte) Digest {
	if len(data) == 0 {
		return Digest{}
	}
	return Digest{size: len(data), sum: maphash.Bytes(digestSeed, data)}
}
