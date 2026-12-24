//go:build !((linux && amd64) || (windows && amd64) || (darwin && (arm64 || amd64)))

package temporalsr

import (
	"errors"
	"unsafe"

	"github.com/trogonengine/gpu/fsr3"
)

type Library struct{}

func open(string, string, uint64) (*Library, error)          { return nil, errors.ErrUnsupported }
func Open(string, string, uintptr) (*Library, error)         { return nil, errors.ErrUnsupported }
func (*Library) invoke(unsafe.Pointer, uint64, uint64) error { return errors.ErrUnsupported }
func (*Library) Call(*fsr3.Frame) error                      { return errors.ErrUnsupported }
func (*Library) vulkanInstance() uint64                      { return 0 }
func (*Library) Close() error                                { return nil }
