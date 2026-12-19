// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package main

import (
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

func TestWriteImagePaddedRows(t *testing.T) {
	const stride = texWidth*bytesPerPixel + 256
	pixels := make([]byte, stride*texHeight)
	for y := range texHeight {
		// Padding must never leak into the PNG.
		pixels[y*stride+texWidth*bytesPerPixel] = 255
		copy(pixels[y*stride:], []byte{255, byte(y), 0, 128})
	}
	path := filepath.Join(t.TempDir(), "padded.png")
	if err := writeImage(path, pixels, stride); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	for y := range texHeight {
		want := color.NRGBA{R: 255, G: byte(y), A: 128}
		if got := img.At(0, y); got != want {
			t.Fatalf("row %d: got %v, want %v", y, got, want)
		}
	}
}
