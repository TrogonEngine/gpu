package pipelinecache

import (
	"errors"
	"os"
	"time"

	"golang.org/x/sys/windows"
)

// Concurrent replacements can briefly leave the old file delete-pending on
// Windows. Retry that contention without deleting the last complete cache.
// The bound also applies when a reader or another process keeps the file open.
func publishBlob(tmp, path string) error {
	for delay := time.Millisecond; ; delay *= 2 {
		err := os.Rename(tmp, path)
		if delay > 64*time.Millisecond || (!errors.Is(err, windows.ERROR_ACCESS_DENIED) && !errors.Is(err, windows.ERROR_SHARING_VIOLATION)) {
			return err
		}
		time.Sleep(delay)
	}
}
