#version 460
#extension GL_EXT_ray_tracing : require

layout(location=0) rayPayloadInEXT uvec4 payload;

void main() {
    payload = uvec4(gl_InstanceCustomIndexEXT, gl_PrimitiveID, floatBitsToUint(gl_HitTEXT), gl_InstanceID);
}
