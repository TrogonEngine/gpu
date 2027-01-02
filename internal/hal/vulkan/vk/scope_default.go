//go:build !(js && wasm) && (!trogonnative || !linux || (!amd64 && !arm64) || android)

package vk

func (*CmdList) TryIndirectScope(bool, CommandBuffer, Buffer, DeviceSize, uint32, uint32) bool {
	return false
}
