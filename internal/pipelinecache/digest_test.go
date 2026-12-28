// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

package pipelinecache

import "testing"

func TestDigestOf(t *testing.T) {
	blob := []byte("driver-isa-cache")
	same := append([]byte(nil), blob...)
	if DigestOf(blob) != DigestOf(same) {
		t.Fatal("equal blobs have different digests")
	}
	same[len(same)-1]++
	if DigestOf(blob) == DigestOf(same) {
		t.Fatal("a changed byte kept the digest")
	}
	if DigestOf(blob) == DigestOf(blob[:len(blob)-1]) {
		t.Fatal("a shorter blob kept the digest")
	}
	if DigestOf(nil) != (Digest{}) || DigestOf([]byte{}) != (Digest{}) {
		t.Fatal("empty blobs must have the zero digest")
	}
	if DigestOf(blob) == (Digest{}) {
		t.Fatal("a non-empty blob has the zero digest")
	}
}
