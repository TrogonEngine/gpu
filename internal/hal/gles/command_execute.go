// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/gles/gl"
)

// maxDrainedGLErrors bounds the glGetError calls after a command buffer: a
// context may keep several error flags, and a lost context can keep
// returning an error.
const maxDrainedGLErrors = 8

// executeCommands runs a command buffer's recorded commands on ctx and
// reports GL errors through hal.Logger.
//
// Every glGetError is a call through the FFI, and on drivers with a GL
// thread (Mesa's glthread) it also waits for that thread. So errors are
// checked once, after the whole command buffer, and drained there so they do
// not surface in a later check. When the logger has debug logging enabled,
// errors are checked after every command instead, as before, so each error
// names the command that raised it.
func executeCommands(ctx *gl.Context, commands []Command) {
	runCommands(ctx, commands, ctx.GetError, hal.Logger().Enabled(context.Background(), slog.LevelDebug))
}

// runCommands is executeCommands with the error query and the per-command
// choice passed in.
func runCommands(ctx *gl.Context, commands []Command, getError func() uint32, perCommand bool) {
	if perCommand {
		for i, cmd := range commands {
			cmd.Execute(ctx)
			if glErr := getError(); glErr != 0 {
				hal.Logger().Warn("gles: GL error after command", "error", fmt.Sprintf("0x%x", glErr), "index", i, "command", commandDetail(cmd))
			}
		}
		return
	}
	for _, cmd := range commands {
		cmd.Execute(ctx)
	}
	for range maxDrainedGLErrors {
		glErr := getError()
		if glErr == 0 {
			return
		}
		hal.Logger().Warn("gles: GL error in command buffer (enable debug logging to find the command)",
			"error", fmt.Sprintf("0x%x", glErr), "commands", len(commands))
	}
}

// commandDetail describes a command for a GL error report.
func commandDetail(cmd Command) string {
	if vaoCmd, ok := cmd.(*BindVAOCommand); ok {
		return fmt.Sprintf("%T{vao=%d}", cmd, vaoCmd.vao)
	}
	return fmt.Sprintf("%T", cmd)
}
