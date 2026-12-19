// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package core

import "errors"

// ErrReleased is returned when operating on a released resource. It lives in
// the shared leaf because every extraction child returns it (buffer, queue,
// encoder, pipeline, instance and device all report a released handle) and the
// root re-exports the same value, so errors.Is keeps working through the public
// API (ADR-070 §15.1). The message is the public one, unchanged.
//
// Native and browser builds share this declaration. Both re-export the same
// sentinel at the root so errors.Is works across package boundaries.
var ErrReleased = errors.New("wgpu: resource already released")
