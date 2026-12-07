// Microbenchmark: the Metal graph's int8 GEMV (q36_dot_i8_vec4, copied), a wider variant, and a
// plain read of the same bytes, on the decode step's matrix shapes. Matrices rotate through more
// than the system cache holds so the reads come from DRAM.
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static const char *src =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct args { uint in, out; };\n"
"kernel void cur(device const char *q [[buffer(0)]], device const float *sc [[buffer(1)]],\n"
"  device const float *x [[buffer(2)]], device float *y [[buffer(3)]], constant args &p [[buffer(4)]],\n"
"  uint z [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {\n"
"  if (z >= p.out) return;\n"
"  device const char *qr = q + ulong(z) * p.in;\n"
"  float4 acc = 0;\n"
"  for (uint i = uint(lane) * 4; i < p.in; i += 128) {\n"
"    char4 w = char4(*(device const packed_char4 *)(qr + i));\n"
"    acc = fma(float4(w), float4(*(device const packed_float4 *)(x + i)), acc);\n"
"  }\n"
"  float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));\n"
"  if (lane == 0) y[z] = s * sc[z];\n"
"}\n"
// NR rows a simdgroup, 16 bytes a lane a step, two simdgroups a threadgroup
"template<int NR> void wide_n(device const char *q, device const float *sc, device const float *x,\n"
"  device float *y, constant args &p, uint tg, ushort sg, ushort lane) {\n"
"  uint o0 = (tg * 2 + sg) * NR;\n"
"  if (o0 >= p.out) return;\n"
"  float4 acc[NR];\n"
"  for (int r = 0; r < NR; r++) acc[r] = 0;\n"
"  for (uint i = uint(lane) * 16; i < p.in; i += 512) {\n"
"    float4 x0 = *(device const float4 *)(x + i), x1 = *(device const float4 *)(x + i + 4);\n"
"    float4 x2 = *(device const float4 *)(x + i + 8), x3 = *(device const float4 *)(x + i + 12);\n"
"    for (int r = 0; r < NR; r++) {\n"
"      uint4 w = *(device const uint4 *)(q + ulong(o0 + r) * p.in + i);\n"
"      acc[r] = fma(float4(as_type<char4>(w.x)), x0, acc[r]);\n"
"      acc[r] = fma(float4(as_type<char4>(w.y)), x1, acc[r]);\n"
"      acc[r] = fma(float4(as_type<char4>(w.z)), x2, acc[r]);\n"
"      acc[r] = fma(float4(as_type<char4>(w.w)), x3, acc[r]);\n"
"    }\n"
"  }\n"
"  for (int r = 0; r < NR; r++) {\n"
"    float s = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));\n"
"    if (lane == 0 && o0 + r < p.out) y[o0 + r] = s * sc[o0 + r];\n"
"  }\n"
"}\n"
"kernel void wide4(device const char *q [[buffer(0)]], device const float *sc [[buffer(1)]],\n"
"  device const float *x [[buffer(2)]], device float *y [[buffer(3)]], constant args &p [[buffer(4)]],\n"
"  uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],\n"
"  ushort lane [[thread_index_in_simdgroup]]) { wide_n<4>(q, sc, x, y, p, tg, sg, lane); }\n"
"kernel void wide2(device const char *q [[buffer(0)]], device const float *sc [[buffer(1)]],\n"
"  device const float *x [[buffer(2)]], device float *y [[buffer(3)]], constant args &p [[buffer(4)]],\n"
"  uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],\n"
"  ushort lane [[thread_index_in_simdgroup]]) { wide_n<2>(q, sc, x, y, p, tg, sg, lane); }\n"
// the bytes alone: each thread reads 16 bytes a step over its share, one sum a threadgroup kept
"kernel void readonly(device const uint4 *q [[buffer(0)]], device float *y [[buffer(3)]],\n"
"  constant args &p [[buffer(4)]], uint gid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {\n"
"  uint total = p.in / 16 * p.out; uint acc = 0;\n"
"  for (uint i = gid; i < total; i += n) { uint4 w = q[i]; acc ^= w.x ^ w.y ^ w.z ^ w.w; }\n"
"  if (acc == 0x12345678u) y[0] = float(acc);\n"
"}\n";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(src) options:nil error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        const char *names[] = {"cur", "wide2", "wide4", "readonly"};
        id<MTLComputePipelineState> ps[4];
        for (int k = 0; k < 4; k++)
            ps[k] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(names[k])] error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        struct { unsigned in, out; const char *what; } shapes[] = {
            {2048, 8192, "DeltaNet qkv 2048x8192"}, {2048, 4096, "DeltaNet z 2048x4096"},
            {4096, 2048, "out proj 4096x2048"}, {2048, 512, "shared expert 2048x512"},
            {512, 2048, "shared down 512x2048"}, {2048, 248320, "LM head 2048x248320"},
        };
        const size_t pool_bytes = (size_t)640 << 20;  /* more than the system cache */
        id<MTLBuffer> pool = [dev newBufferWithLength:pool_bytes options:MTLResourceStorageModeShared];
        signed char *pq = (signed char *)pool.contents;
        srand(1);
        for (size_t i = 0; i < pool_bytes; i++) pq[i] = (signed char)(rand() % 255 - 127);
        id<MTLBuffer> sc = [dev newBufferWithLength:248320 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> x = [dev newBufferWithLength:4096 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y[4];
        for (int k = 0; k < 4; k++) y[k] = [dev newBufferWithLength:248320 * 4 options:MTLResourceStorageModeShared];
        for (int i = 0; i < 248320; i++) ((float *)sc.contents)[i] = 0.01f;
        for (int i = 0; i < 4096; i++) ((float *)x.contents)[i] = sinf((float)i);
        printf("%-26s %8s %10s %10s %10s %10s   (GB/s; us a call for cur)\n", "shape", "MB", "cur", "wide2", "wide4", "read");
        for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++) {
            struct { unsigned in, out; } a = {shapes[s].in, shapes[s].out};
            size_t bytes = (size_t)a.in * a.out;
            size_t copies = pool_bytes / bytes; if (copies < 1) copies = 1;
            int calls = bytes > (64u << 20) ? 20 : 400;
            double gbs[4], us_cur = 0;
            for (int k = 0; k < 4; k++) {
                double best = 1e9;
                for (int rep = 0; rep < 3; rep++) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];   /* serial: calls in order */
                    [e setComputePipelineState:ps[k]];
                    [e setBuffer:sc offset:0 atIndex:1];
                    [e setBuffer:x offset:0 atIndex:2];
                    [e setBuffer:y[k] offset:0 atIndex:3];
                    [e setBytes:&a length:sizeof a atIndex:4];
                    for (int c = 0; c < calls; c++) {
                        [e setBuffer:pool offset:(c % copies) * bytes atIndex:0];
                        if (k == 0) [e dispatchThreadgroups:MTLSizeMake(a.out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        else if (k == 1) [e dispatchThreadgroups:MTLSizeMake((a.out + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        else if (k == 2) [e dispatchThreadgroups:MTLSizeMake((a.out + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        else [e dispatchThreads:MTLSizeMake(32 * 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double t = cb.GPUEndTime - cb.GPUStartTime;
                    if (t < best) best = t;
                }
                gbs[k] = (double)bytes * calls / best / 1e9;
                if (k == 0) us_cur = best / calls * 1e6;
            }
            /* the variants against the copy of today's kernel */
            float md = 0;
            for (unsigned i = 0; i < a.out; i++) {
                float c = ((float *)y[0].contents)[i];
                for (int k = 1; k < 3; k++) {
                    float d = fabsf(((float *)y[k].contents)[i] - c) / (fabsf(c) + 1e-3f);
                    if (d > md) md = d;
                }
            }
            printf("%-26s %8.1f %10.1f %10.1f %10.1f %10.1f   %.1f us, max rel diff %.1e\n", shapes[s].what,
                   bytes / 1048576.0, gbs[0], gbs[1], gbs[2], gbs[3], us_cur, md);
        }
    }
    return 0;
}
