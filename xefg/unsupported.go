//go:build !windows || !amd64

package xefg

import (
	"errors"
	"unsafe"
)

const supported = false

func open(string, unsafe.Pointer, unsafe.Pointer, unsafe.Pointer, unsafe.Pointer, unsafe.Pointer, uintptr) (driver, unsafe.Pointer, error) {
	return nil, nil, errors.ErrUnsupported
}
