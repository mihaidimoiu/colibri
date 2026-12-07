// What one small dispatch costs the GPU: N dispatches of a kernel that touches a 2048-float row
// (an RMSNorm's size), in a serial encoder, a concurrent one with a barrier after each (as the
// graph's dependent steps), and a concurrent one with no barriers (independent work).
#import <Metal/Metal.h>
#include <stdio.h>

static const char *src =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void tiny(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
"  if (i < 2048) a[i] = a[i] * 0.999f + 0.001f;\n"
"}\n";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(src) options:nil error:&err];
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiny"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> buf = [dev newBufferWithLength:2048 * 4 * 64 options:MTLResourceStorageModeShared];
        const int N = 1000;
        const char *mode[] = {"serial encoder", "concurrent, a barrier after each", "concurrent, no barriers (64 buffers)"};
        for (int m = 0; m < 3; m++) {
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e =
                    [cb computeCommandEncoderWithDispatchType:m ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
                [e setComputePipelineState:ps];
                for (int i = 0; i < N; i++) {
                    [e setBuffer:buf offset:(m == 2 ? (i % 64) * 2048 * 4 : 0) atIndex:0];
                    [e dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (m == 1) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double t = cb.GPUEndTime - cb.GPUStartTime;
                if (t < best) best = t;
            }
            printf("%-40s %6.2f us a dispatch\n", mode[m], best / N * 1e6);
        }
    }
    return 0;
}
