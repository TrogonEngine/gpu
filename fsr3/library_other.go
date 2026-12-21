//go:build !linux || !amd64

package fsr3

import "errors"

type Library struct{}

func Open(string) (*Library, error) { return nil, errors.ErrUnsupported }
func (*Library) Call(*Frame) error  { return errors.ErrUnsupported }
func (*Library) Close() error       { return nil }
