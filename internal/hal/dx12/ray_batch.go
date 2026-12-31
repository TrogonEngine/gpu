//go:build windows && (amd64 || arm64)

package dx12

import (
	_ "embed"
	"errors"
	"sync"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/trogonengine/gpu/internal/hal"
	"github.com/trogonengine/gpu/internal/hal/dx12/d3d12"
)

//go:generate dxc -T lib_6_3 -O3 -WX -Fo closest.dxil closest.hlsl

//go:embed closest.dxil
var closestLibrary []byte

var _ hal.RayPipelineDevice = (*Device)(nil)

type closestHitPipeline struct {
	once  sync.Once
	err   error
	root  *d3d12.ID3D12RootSignature
	state *d3d12.ID3D12StateObject
	table []byte
}

func (p *closestHitPipeline) destroy() {
	if p.state != nil {
		p.state.Release()
		p.state = nil
	}
	if p.root != nil {
		p.root.Release()
		p.root = nil
	}
	p.table = nil
}

func (p *closestHitPipeline) init(d *Device) error {
	dev := d.raw.QueryDevice5()
	if dev == nil {
		return errors.New("dx12: no DXR device")
	}
	defer dev.Release()
	params := [3]d3d12.D3D12_ROOT_PARAMETER{
		{ParameterType: d3d12.D3D12_ROOT_PARAMETER_TYPE_SRV},
		{ParameterType: d3d12.D3D12_ROOT_PARAMETER_TYPE_SRV},
		{ParameterType: d3d12.D3D12_ROOT_PARAMETER_TYPE_UAV},
	}
	// t0 is the scene, t1 is the input ray buffer, u0 receives hits.
	(*d3d12.D3D12_ROOT_DESCRIPTOR)(unsafe.Pointer(&params[1].Union)).ShaderRegister = 1
	desc := d3d12.D3D12_ROOT_SIGNATURE_DESC{NumParameters: 3, Parameters: &params[0]}
	blob, diagnostic, err := d.instance.d3d12Lib.SerializeRootSignature(&desc, d3d12.D3D_ROOT_SIGNATURE_VERSION_1_0)
	if diagnostic != nil {
		defer diagnostic.Release()
	}
	if err != nil {
		return err
	}
	defer blob.Release()
	p.root, err = d.raw.CreateRootSignature(0, blob.GetBufferPointer(), blob.GetBufferSize())
	if err != nil {
		return err
	}
	p.state, err = dev.CreateTrianglePipeline(p.root, closestLibrary)
	if err != nil {
		return err
	}
	p.table, err = p.state.ShaderTable()
	return err
}

// SupportsRayPipeline is only queried after the device has granted
// FeatureRayQuery, which requires DXR 1.1 and shader model 6.5.
func (d *Device) SupportsRayPipeline() bool {
	return d.raw != nil && d.shaderModel >= d3d12.D3D_SHADER_MODEL_6_5
}

func (d *Device) EncodeRayBatch(enc hal.CommandEncoder, b hal.RayBatch) (func(), error) {
	e, ok := enc.(*CommandEncoder)
	if !ok || e.device != d || !e.isRecording || !d.SupportsRayPipeline() || b.Count == 0 {
		return nil, errors.New("dx12: invalid ray dispatch")
	}
	list := e.cmdList.QueryCommandList4()
	if list == nil {
		return nil, errors.New("dx12: no DXR command list")
	}
	defer list.Release()
	p := &d.closestHits
	p.once.Do(func() {
		p.err = p.init(d)
		if p.err != nil {
			p.destroy()
		}
	})
	if p.err != nil {
		return nil, p.err
	}
	table, err := d.CreateBuffer(&hal.BufferDescriptor{Size: uint64(len(p.table)), Usage: gputypes.BufferUsageMapWrite, Label: "ray-shader-table"})
	if err != nil {
		return nil, err
	}
	release := func() { d.DestroyBuffer(table) }
	if err := b.WriteFreshBuffer(table, 0, p.table); err != nil {
		return release, err
	}
	scene := d.GetAccelerationStructureDeviceAddress(b.Scene)
	base, rays, hits := table.(*Buffer).gpuVA, b.Rays.(*Buffer).gpuVA, b.Hits.(*Buffer).gpuVA
	if base == 0 || base%64 != 0 || scene == 0 || rays == 0 || hits == 0 {
		return release, errors.New("dx12: invalid ray buffer address")
	}
	// Input and shader tables are non-pixel reads. The tracker also
	// transitions the result from UAV to COPY_SOURCE in CopyBufferToBuffer.
	read := hal.BufferUsageTransition{NewUsage: gputypes.BufferUsageBlasInput}
	e.TransitionBuffers([]hal.BufferBarrier{
		{Buffer: table, Usage: read}, {Buffer: b.Rays, Usage: read},
		{Buffer: b.Hits, Usage: hal.BufferUsageTransition{NewUsage: gputypes.BufferUsageStorage}},
	})
	e.cmdList.SetComputeRootSignature(p.root)
	list.DispatchRays(p.state, base, scene, rays, hits, b.Count)
	e.CopyBufferToBuffer(b.Hits, b.Readback, []hal.BufferCopy{{Size: uint64(b.Count) * hal.RayHitBytes}})
	return release, nil
}
