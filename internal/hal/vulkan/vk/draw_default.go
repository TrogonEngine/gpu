//go:build !(js && wasm) && (!trogonnative || !linux || (!amd64 && !arm64) || android)

package vk

func (*Commands) tryNativeDraw(CommandBuffer, uint32, uint32, uint32, uint32) bool {
	return false
}

func (*Commands) tryNativeDrawIndexed(CommandBuffer, uint32, uint32, uint32, int32, uint32) bool {
	return false
}

func (*CmdList) TryIndirectScope(bool, CommandBuffer, Buffer, DeviceSize, uint32, uint32) bool {
	return false
}
