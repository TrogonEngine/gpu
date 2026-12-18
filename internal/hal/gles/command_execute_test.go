// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"bytes"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/gles/gl"
)

// recordedCommand appends its name to a shared log when executed.
type recordedCommand struct {
	name string
	log  *[]string
}

func (c *recordedCommand) Execute(*gl.Context) { *c.log = append(*c.log, c.name) }

// fakeGLErrors returns the queued errors in order, then 0 (or sticky forever
// when sticky is set), and counts the calls.
type fakeGLErrors struct {
	queue  []uint32
	sticky uint32
	calls  int
}

func (f *fakeGLErrors) get() uint32 {
	f.calls++
	if len(f.queue) > 0 {
		e := f.queue[0]
		f.queue = f.queue[1:]
		return e
	}
	return f.sticky
}

// captureHALLog routes hal.Logger to a buffer for the test.
func captureHALLog(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	prev := hal.Logger()
	hal.SetLogger(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})))
	t.Cleanup(func() { hal.SetLogger(prev) })
	return &buf
}

func recordedCommands(log *[]string, names ...string) []Command {
	cmds := make([]Command, len(names))
	for i, n := range names {
		cmds[i] = &recordedCommand{name: n, log: log}
	}
	return cmds
}

// TestRunCommandsChecksErrorsOncePerBuffer checks that without per-command
// checking the commands run in order and glGetError is called once when
// there is no error.
func TestRunCommandsChecksErrorsOncePerBuffer(t *testing.T) {
	logBuf := captureHALLog(t)
	var ran []string
	errs := &fakeGLErrors{}
	runCommands(nil, recordedCommands(&ran, "a", "b", "c", "d"), errs.get, false)
	if want := []string{"a", "b", "c", "d"}; !slices.Equal(ran, want) {
		t.Fatalf("ran %v, want %v", ran, want)
	}
	if errs.calls != 1 {
		t.Fatalf("glGetError calls = %d, want 1", errs.calls)
	}
	if logBuf.Len() != 0 {
		t.Fatalf("unexpected log output: %s", logBuf)
	}
}

// TestRunCommandsDrainsErrors checks that every pending error is reported
// after the buffer, and that a context that keeps returning an error is
// queried a bounded number of times.
func TestRunCommandsDrainsErrors(t *testing.T) {
	logBuf := captureHALLog(t)
	var ran []string
	errs := &fakeGLErrors{queue: []uint32{0x502, 0x501}}
	runCommands(nil, recordedCommands(&ran, "a", "b"), errs.get, false)
	if errs.calls != 3 {
		t.Fatalf("glGetError calls = %d, want 3", errs.calls)
	}
	out := logBuf.String()
	if strings.Count(out, "GL error in command buffer") != 2 || !strings.Contains(out, "0x502") || !strings.Contains(out, "0x501") {
		t.Fatalf("log = %s, want both errors reported", out)
	}

	sticky := &fakeGLErrors{sticky: 0x507}
	runCommands(nil, recordedCommands(&ran, "a"), sticky.get, false)
	if sticky.calls != maxDrainedGLErrors {
		t.Fatalf("glGetError calls on a sticky error = %d, want %d", sticky.calls, maxDrainedGLErrors)
	}
}

// TestRunCommandsPerCommand checks that per-command checking queries
// glGetError after every command and names the command that raised the
// error.
func TestRunCommandsPerCommand(t *testing.T) {
	logBuf := captureHALLog(t)
	var ran []string
	cmds := recordedCommands(&ran, "a", "b", "c")
	errs := &fakeGLErrors{queue: []uint32{0, 0, 0x502}}
	runCommands(nil, cmds, errs.get, true)
	if errs.calls != len(cmds) {
		t.Fatalf("glGetError calls = %d, want %d", errs.calls, len(cmds))
	}
	out := logBuf.String()
	if strings.Count(out, "GL error after command") != 1 || !strings.Contains(out, "index=2") ||
		!strings.Contains(out, "*gles.recordedCommand") {
		t.Fatalf("log = %s, want the error attributed to command 2", out)
	}
	if got := commandDetail(&BindVAOCommand{vao: 7}); got != "*gles.BindVAOCommand{vao=7}" {
		t.Fatalf("commandDetail(BindVAOCommand) = %q", got)
	}
}
