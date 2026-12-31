//go:build windows && (amd64 || arm64)

package d3d12

import (
	"fmt"
	"syscall"
	"unsafe"
)

// D3D12_STATE_OBJECT_DESC and the subobjects used by a single triangle
// hit group. All exports share the global root signature and shader config.
type stateObjectDesc struct {
	kind, count uint32
	parts       *stateSubobject
}
type stateSubobject struct {
	kind uint32
	desc unsafe.Pointer
}
type libraryDesc struct {
	code    D3D12_SHADER_BYTECODE
	count   uint32
	exports unsafe.Pointer
}
type hitGroupDesc struct {
	name                          *uint16
	kind                          uint32
	anyHit, closest, intersection *uint16
}

type ID3D12StateObject struct {
	vtbl *struct{ query, addRef, release uintptr }
}
type stateProperties struct {
	vtbl *struct{ query, addRef, release, getIdentifier uintptr }
}

var iidStateObject = GUID{0x47016943, 0xfca8, 0x4594, [8]byte{0x93, 0xea, 0xaf, 0x25, 0x8b, 0x55, 0x34, 0x6d}}
var iidStateProperties = GUID{0xde5fa827, 0x9bf9, 0x4f26, [8]byte{0x89, 0xff, 0xd7, 0xf5, 0x6f, 0xde, 0x38, 0x60}}

// CreateTrianglePipeline links the DXIL library with a single closest-hit
// group, a 16-byte payload, two float barycentrics and recursion depth one.
func (d *ID3D12Device5) CreateTrianglePipeline(root *ID3D12RootSignature, dxil []byte) (*ID3D12StateObject, error) {
	if root == nil || len(dxil) == 0 {
		return nil, fmt.Errorf("d3d12: missing root signature or DXIL")
	}
	lib := libraryDesc{code: D3D12_SHADER_BYTECODE{ShaderBytecode: unsafe.Pointer(&dxil[0]), BytecodeLength: uintptr(len(dxil))}}
	groupName, _ := syscall.UTF16PtrFromString("Triangles")
	closest, _ := syscall.UTF16PtrFromString("Closest")
	group := hitGroupDesc{name: groupName, closest: closest}
	shaderConfig := [2]uint32{16, 8}
	depth := uint32(1)
	parts := [...]stateSubobject{
		{1, unsafe.Pointer(&root)},         // GLOBAL_ROOT_SIGNATURE
		{5, unsafe.Pointer(&lib)},          // DXIL_LIBRARY
		{9, unsafe.Pointer(&shaderConfig)}, // RAYTRACING_SHADER_CONFIG
		{10, unsafe.Pointer(&depth)},       // RAYTRACING_PIPELINE_CONFIG
		{11, unsafe.Pointer(&group)},       // HIT_GROUP
	}
	desc := stateObjectDesc{3, uint32(len(parts)), &parts[0]} // RAYTRACING_PIPELINE
	var state *ID3D12StateObject
	hr, _, _ := syscall.SyscallN(d.vtbl.CreateStateObject, uintptr(unsafe.Pointer(d)), uintptr(unsafe.Pointer(&desc)), uintptr(unsafe.Pointer(&iidStateObject)), uintptr(unsafe.Pointer(&state)))
	if int32(hr) < 0 || state == nil {
		return nil, fmt.Errorf("d3d12: CreateStateObject: HRESULT %#x", uint32(hr))
	}
	return state, nil
}

// Release returns a diagnostic reference count in COM. It has no HRESULT.
func (s *ID3D12StateObject) Release() {
	_, _, _ = syscall.SyscallN(s.vtbl.release, uintptr(unsafe.Pointer(s)))
}

// ShaderTable copies the identifiers while ID3D12StateObjectProperties
// is alive. Each 32-byte identifier starts at a separate 64-byte boundary.
func (s *ID3D12StateObject) ShaderTable() ([]byte, error) {
	var props *stateProperties
	hr, _, _ := syscall.SyscallN(s.vtbl.query, uintptr(unsafe.Pointer(s)), uintptr(unsafe.Pointer(&iidStateProperties)), uintptr(unsafe.Pointer(&props)))
	if int32(hr) < 0 || props == nil {
		return nil, fmt.Errorf("d3d12: ID3D12StateObjectProperties: HRESULT %#x", uint32(hr))
	}
	defer func() {
		_, _, _ = syscall.SyscallN(props.vtbl.release, uintptr(unsafe.Pointer(props)))
	}()
	table := make([]byte, 192)
	for i, name := range [...]string{"Generate", "Miss", "Triangles"} {
		export, _ := syscall.UTF16PtrFromString(name)
		raw, _, _ := syscall.SyscallN(props.vtbl.getIdentifier, uintptr(unsafe.Pointer(props)), uintptr(unsafe.Pointer(export)))
		if raw == 0 {
			return nil, fmt.Errorf("d3d12: missing ray shader %s", name)
		}
		id := *(**[32]byte)(unsafe.Pointer(&raw))
		copy(table[64*i:], id[:])
	}
	return table, nil
}

type rayDispatchDesc struct {
	generation           [2]uint64
	miss, hit, callable  [3]uint64
	width, height, depth uint32
}

// DispatchRays binds the global t0, t1 and u0 root descriptors and launches
// one ray per input. The caller sets the global compute root signature.
func (c *ID3D12GraphicsCommandList4) DispatchRays(state *ID3D12StateObject, table, scene, rays, hits uint64, count uint32) {
	// These ID3D12GraphicsCommandList4 methods return void and do not
	// define a Win32 last error.
	self := uintptr(unsafe.Pointer(c))
	_, _, _ = syscall.SyscallN(c.vtbl.SetComputeRootShaderResourceView, self, 0, uintptr(scene))
	_, _, _ = syscall.SyscallN(c.vtbl.SetComputeRootShaderResourceView, self, 1, uintptr(rays))
	_, _, _ = syscall.SyscallN(c.vtbl.SetComputeRootUnorderedAccessView, self, 2, uintptr(hits))
	_, _, _ = syscall.SyscallN(c.vtbl.SetPipelineState1, self, uintptr(unsafe.Pointer(state)))
	desc := rayDispatchDesc{generation: [2]uint64{table, 32}, miss: [3]uint64{table + 64, 32, 32}, hit: [3]uint64{table + 128, 32, 32}, width: count, height: 1, depth: 1}
	_, _, _ = syscall.SyscallN(c.vtbl.DispatchRays, self, uintptr(unsafe.Pointer(&desc)))
}

// Check the native ABI at cross-compile time.
var (
	_ [104]byte = [unsafe.Sizeof(rayDispatchDesc{})]byte{}
	_ [40]byte  = [unsafe.Sizeof(hitGroupDesc{})]byte{}
	_ [16]byte  = [unsafe.Sizeof(stateObjectDesc{})]byte{}
	_ [16]byte  = [unsafe.Sizeof(stateSubobject{})]byte{}
	_ [32]byte  = [unsafe.Sizeof(libraryDesc{})]byte{}
)
