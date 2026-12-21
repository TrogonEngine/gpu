//go:build !windows

package pipelinecache

import "os"

func publishBlob(tmp, path string) error { return os.Rename(tmp, path) }
