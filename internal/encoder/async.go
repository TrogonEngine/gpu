//go:build !(js && wasm)

package encoder

import "errors"

// ErrAsyncCommand is a command an encoder for the device's second queue
// cannot record.
var ErrAsyncCommand = errors.New("not on the queue for asynchronous compute, which only computes with direct sizes and copies buffers")
