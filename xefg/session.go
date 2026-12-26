// Package xefg coordinates one Intel XeSS-FG proxy swapchain and XeLL timeline.
// Only an explicitly prepared DX12 surface loads the vendor libraries.
package xefg

import (
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"unsafe"
)

// Constants matches xefg_swapchain_frame_constant_data_t. Matrices are
// row-major for row vectors. The texture motion is current-to-previous UV.
type Constants struct {
	View, Projection                 [16]float32
	JitterX, JitterY, ScaleX, ScaleY float32
	Reset                            uint32
	ElapsedMS                        float32
}

type Status struct {
	Frames  uint32
	Result  int32
	Enabled uint32
}

type Inputs struct {
	Constants
	Width, Height, RenderWidth, RenderHeight uint32
	HUDLess, Depth, Motion                   uintptr
}

type driver interface {
	enable(bool) error
	sleep(uint32) error
	mark(uint32, uint32) error
	tag(uint32, uintptr, Inputs) error
	presentID(uint32) error
	status() (Status, error)
	close() error
}

const (
	idle = iota
	simulation
	rendering
	tagged
	presenting
)

// Session is owned by one swapchain. Calls are serialized with presentation.
type Session struct {
	mu      sync.Mutex
	dir     string
	api     driver
	device  uintptr
	frame   uint32
	stage   int
	last    Status
	enabled bool
}

var pending struct {
	sync.Mutex
	session *Session
}

// Prepare reserves the next DX12 HWND swapchain. Call Cancel after creation,
// including on failure. An attached session lives until surface teardown.
func Prepare(dir string) (*Session, error) {
	if !supported {
		return nil, errors.ErrUnsupported
	}
	if !filepath.IsAbs(dir) {
		return nil, fmt.Errorf("xefg: expected an absolute SDK runtime directory")
	}
	pending.Lock()
	defer pending.Unlock()
	if pending.session != nil {
		return nil, fmt.Errorf("xefg: another surface is being prepared")
	}
	s := &Session{dir: dir}
	pending.session = s
	return s, nil
}

func (s *Session) Cancel() {
	pending.Lock()
	defer pending.Unlock()
	if pending.session == s {
		pending.session = nil
	}
}

// Attach is called by the DX12 HAL before acquiring any back buffers.
func Attach(device, queue, desc, factory, iid unsafe.Pointer, hwnd uintptr) (*Session, unsafe.Pointer, error) {
	pending.Lock()
	defer pending.Unlock()
	s := pending.session
	if s == nil {
		return nil, nil, nil
	}
	pending.session = nil
	if hwnd == 0 {
		return nil, nil, fmt.Errorf("xefg: requires a window swapchain")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	api, wrapped, err := open(s.dir, device, queue, desc, factory, iid, hwnd)
	if err != nil {
		return nil, nil, err
	}
	s.device = uintptr(device)
	s.api = api
	return s, wrapped, nil
}

func (s *Session) Status() Status { s.mu.Lock(); defer s.mu.Unlock(); return s.last }

// BeginFrame must precede input sampling and simulation.
func (s *Session) BeginFrame() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.api == nil || s.stage != idle {
		return fmt.Errorf("xefg: no idle swapchain")
	}
	s.frame++
	if err := s.api.sleep(s.frame); err != nil {
		return err
	}
	if err := s.api.mark(s.frame, 0); err != nil {
		return err
	}
	s.stage = simulation
	return nil
}

// EndSimulation marks the beginning of render submission.
func (s *Session) EndSimulation() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stage != simulation {
		return fmt.Errorf("xefg: expected simulation")
	}
	if err := s.api.mark(s.frame, 1); err != nil {
		return err
	}
	s.stage = rendering
	return s.api.mark(s.frame, 2)
}

// Tag records copies while the three resources are still valid.
func (s *Session) Tag(device, cmd uintptr, in Inputs) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stage != rendering || s.device != device || cmd == 0 || in.HUDLess == 0 || in.Depth == 0 || in.Motion == 0 || in.Width == 0 || in.Height == 0 || in.RenderWidth == 0 || in.RenderHeight == 0 {
		return fmt.Errorf("xefg: invalid frame resources or simulation state")
	}
	if !s.enabled {
		in.Reset = 1
	}
	if err := s.api.tag(s.frame, cmd, in); err != nil {
		return err
	}
	s.stage = tagged
	return nil
}

// Abort discards a frame that could not be submitted.
func (s *Session) Abort() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.abort()
}

func (s *Session) abort() error {
	if s.stage == presenting {
		return fmt.Errorf("xefg: present in progress")
	}
	if s.stage == simulation {
		_ = s.api.mark(s.frame, 1)
	}
	if s.stage == rendering || s.stage == tagged {
		_ = s.api.mark(s.frame, 3)
	}
	s.stage = idle
	if s.enabled {
		if err := s.api.enable(false); err != nil {
			return err
		}
		s.enabled = false
	}
	return nil
}

// BeforePresent disables interpolation on incomplete or untagged frames.
func (s *Session) BeforePresent() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stage != tagged {
		return s.abort()
	}
	if !s.enabled {
		if err := s.api.enable(true); err != nil {
			return err
		}
		s.enabled = true
	}
	if err := s.api.presentID(s.frame); err != nil {
		return err
	}
	if err := s.api.mark(s.frame, 3); err != nil {
		return err
	}
	if err := s.api.mark(s.frame, 4); err != nil {
		return err
	}
	s.stage = presenting
	return nil
}

func (s *Session) AfterPresent(success bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stage != presenting {
		return nil
	}
	s.stage = idle
	err := s.api.mark(s.frame, 5)
	if !success {
		return errors.Join(err, s.abort())
	}
	st, result := s.api.status()
	s.last = st
	return errors.Join(err, result)
}

// Close releases the contexts after the HAL drops its proxy reference.
func (s *Session) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.api == nil {
		return nil
	}
	err := s.api.close()
	s.api = nil
	s.stage = idle
	s.enabled = false
	return err
}
