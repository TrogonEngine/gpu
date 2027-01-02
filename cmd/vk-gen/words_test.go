// SPDX-License-Identifier: MIT

package main

import (
	"bytes"
	"go/format"
	"os"
	"path/filepath"
	"testing"
)

func TestGeneratedWordCalls(t *testing.T) {
	registry, err := parseSpec("vk.xml")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := generateCommands(registry, dir); err != nil {
		t.Fatal(err)
	}
	const name = "commands_gen.go"
	src, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	got, err := format.Source(src)
	if err != nil {
		t.Fatal(err)
	}
	want, err := os.ReadFile(filepath.Join("..", "..", "internal", "hal", "vulkan", "vk", name))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, bytes.ReplaceAll(want, []byte("\r\n"), []byte("\n"))) {
		t.Fatal("regenerate commands_gen.go with vk-gen")
	}
	branches := bytes.Split(got, []byte("if useWordCalls {"))
	if len(branches)-1 != len(wordSignatures) {
		t.Fatalf("got %d specialized calls, want %d", len(branches)-1, len(wordSignatures))
	}
	for _, branch := range branches[1:] {
		body, _, ok := bytes.Cut(branch, []byte("\n\t}"))
		arguments, after, invoked := bytes.Cut(body, []byte("call.Invoke()"))
		if !ok || !invoked {
			t.Fatalf("incomplete native call %s", body)
		}
		for _, arg := range bytes.Split(arguments, []byte("uintptr(unsafe.Pointer("))[1:] {
			param, _, _ := bytes.Cut(arg, []byte(")"))
			if !bytes.Contains(after, []byte("ffiEscape(unsafe.Pointer("+string(param)+"))")) {
				t.Errorf("missing pointer lifetime guard for %s in %s", param, body)
			}
		}
	}
}

func TestWordCallFallback(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "fallback")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	for _, tc := range []struct {
		name string
		sig  commandSignature
	}{
		{"vkOther", commandSignature{"void", []string{"handle"}}},
		{"vkCmdDraw", commandSignature{"void", []string{"handle", "f32"}}},
		{"vkCmdDraw", commandSignature{"void", make([]string, 11)}},
		{"vkCmdDraw", commandSignature{"Result", []string{"handle"}}},
		{"vkGetEventStatus", commandSignature{"Result", []string{"handle", "ptr"}}},
	} {
		writeWordCall(f, tc.name, "entry", tc.sig, make([]Param, len(tc.sig.paramTypes)))
	}
	info, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	if info.Size() != 0 {
		t.Fatal("emitted native call for an unsupported signature")
	}
}
