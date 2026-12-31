RaytracingAccelerationStructure scene : register(t0);
ByteAddressBuffer rays : register(t1);
RWByteAddressBuffer hits : register(u0);

struct Hit { uint4 result; };

[shader("raygeneration")]
void Generate() {
    uint index = DispatchRaysIndex().x;
    float4 a = asfloat(rays.Load4(index * 32));
    float4 b = asfloat(rays.Load4(index * 32 + 16));
    RayDesc ray;
    ray.Origin = a.xyz;
    ray.TMin = a.w;
    ray.Direction = b.xyz;
    ray.TMax = b.w;
    Hit payload = (Hit)0;
    TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 255, 0, 0, 0, ray, payload);
    hits.Store4(index * 16, payload.result);
}

[shader("miss")]
void Miss(inout Hit payload) {
    payload.result = uint4(~0u, ~0u, 0u, ~0u);
}

[shader("closesthit")]
void Closest(inout Hit payload, BuiltInTriangleIntersectionAttributes attributes) {
    payload.result = uint4(InstanceID(), PrimitiveIndex(), asuint(RayTCurrent()), InstanceIndex());
}
