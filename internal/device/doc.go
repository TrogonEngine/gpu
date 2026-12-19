// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

// Package device holds the device domain's implementation (ADR-070 S11).
//
// A device orchestrates every other domain: it creates resources against the
// core state, encodes through the command encoder, submits through the queue,
// and tears down the surfaces configured against it. At S11 the orchestration
// leaves the root package, which keeps the public Device declaration layer
// over it.
//
// The native device uses the interface in seams_native.go to find surfaces
// configured against it and unregister itself during teardown.
package device
