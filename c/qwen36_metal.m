/* Metal glue for the Qwen3.6 engine.
 *
 * One device, one queue, one library compiled from metal/qwen36.metal (built
 * into the executable), tensors, file-mapping windows, the command batch and
 * one thin wrapper per kernel. A wrapper checks sizes, binds buffers and
 * dispatches; it knows nothing about the model. qwen36.c decides what runs
 * and in which order. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "qwen36_gpu.h"
#include "ggml_grids.h"
#include "shaders/blockdec_table.h"

static const char q36_source[] = {
#embed "metal/qwen36.metal"
    , 0
};

/* Twins of the argument structs in metal/qwen36.metal: same fields, same order. */
typedef struct { uint32_t n, rows, in, out, mode; float eps; uint32_t group, stride, ld; } q36_dense_args;
typedef struct {
    uint32_t rows, hidden, qh, kv, hd, qd, rotary, heads;
    uint32_t vh, kh, kd, vd, convk, convd, pos, cap;
    uint32_t snap;
    uint32_t low;                               /* DeltaNet: the state has its low plane */
    uint32_t tiled, adirect;                    /* DeltaNet: a GGUF's head order and A (q36_shape) */
} q36_state_args;
typedef struct { uint32_t rows, H, E, K, G, T, shared_gate; } q36_router_args;
typedef struct { uint32_t H, I, K, rows, first, n; uint64_t scales; } q36_expert_args;
typedef struct { uint32_t H, I, K, rows, base, E; uint64_t scales; } q36_expert_tab_args;
typedef struct { uint32_t rows, in, out, type, row_bytes; float scale; uint32_t lpr; } q36_gq_args;
typedef struct {
    uint32_t H, I, K, rows, first, n;
    uint32_t tg, tu, td, rbg, rbu, rbd;
    uint64_t up, down;
    float sg[8], su[8], sd[8];
    uint32_t lpr;                               /* fast mode: a row's lanes (the _vec kernels) */
} q36_expert_gq_args;

enum {
    K_RMSNORM, K_RMSNORM_FAST, K_DOT_I8, K_GATE, K_ADD,
    K_DN_AUX, K_DN_CONV, K_DN_L2, K_DN_DELTA,
    K_ATTN_SPLIT, K_ATTN_ROPE, K_ATTN_KV, K_ATTN, K_ATTN_SCORES, K_ATTN_VALUES,
    K_ROUTER_DOT, K_ROUTER_SOFTMAX, K_ROUTER_SELECT, K_SILU_MUL, K_SHARED_GATE, K_SCALE_ROWS,
    K_EXPERT_GATE_UP, K_EXPERT_DOWN, K_EXPERT_SUM, K_KEEPALIVE, K_DOT_I8_MM,
    K_ATTN_QK, K_ATTN_SOFTMAX, K_ATTN_PV, K_EXPERT_GATE_UP_MM, K_EXPERT_DOWN_MM, K_DN_SCAN, K_ATTN_WEIGHTS,
    K_RMSNORM_ROW, K_ROUTER_SOFTMAX_ROW, K_ROUTER_SELECT_ROW, K_SHARED_GATE_ROW,
    K_DN_DELTA_ROW, K_ATTN_GQA_QK, K_ATTN_GQA_SOFTMAX, K_ATTN_GQA_PV, K_ATTN_GQA_REDUCE,
    K_DOT_I8_VEC4,
    K_DOT_I8_R4_ROWS,
    K_DOT_I8_VEC4_ROWS,
    K_DOT_I8_VEC4_ROWS2, K_DOT_I8_VEC4_ROWS3, K_DOT_I8_VEC4_ROWS4,
    K_DOT_I8_R8_ROWS2, K_DOT_I8_R8_ROWS3, K_DOT_I8_R8_ROWS4,
    K_ATTN_KV_HALF, K_ATTN_QK_HALF, K_ATTN_PV_HALF, K_ATTN_GQA_QK_HALF, K_ATTN_GQA_PV_HALF,
    K_ATTN_QK8, K_ATTN_QK8_HALF, K_ATTN_PV8, K_ATTN_PV8_HALF, K_RMSNORM_WIDE,
    K_ROUTER_SOFTMAX_FAST, K_DN_CHUNK_GRAM, K_DN_CHUNK_INV, K_DN_CHUNK_UW, K_DN_CHUNK_STEP, K_DN_FOLD, K_DN_AUX4,
    K_EXPERT_GATE_UP_MM4, K_EXPERT_DOWN_MM4, K_DOT_I8_R4, K_ROUTER_DOT2,
    K_GQ_DEQUANT, K_DOT_GQ_EXACT, K_DOT_GQ_VEC, K_DOT_GQ_MM, K_DOT_F32, K_EXPERT_GATE_UP_GQ, K_EXPERT_DOWN_GQ,
    K_EXPERT_GATE_UP_GQ_VEC, K_EXPERT_DOWN_GQ_VEC, K_EXPERT_GATE_UP_GQ_MM, K_EXPERT_DOWN_GQ_MM, K_DOT_GQ_ROW32,
    K_EXPERT_GATE_UP_GQ_VEC32, K_EXPERT_DOWN_GQ_VEC16, K_EXPERT_DOWN_GQ_VEC32, K_EXPERT_GATE_UP_GQ_MM4,
    K_EXPERT_DOWN_GQ_MM4, K_EXPERT_GATE_UP_TAB, K_EXPERT_DOWN_TAB, K_EXPERT_GATE_UP_GQ_TAB, K_EXPERT_DOWN_GQ_TAB,
    K_EXPERT_GATE_UP_GQ_VEC_TAB, K_EXPERT_GATE_UP_GQ_VEC32_TAB, K_EXPERT_DOWN_GQ_VEC_TAB, K_EXPERT_DOWN_GQ_VEC16_TAB,
    K_EXPERT_DOWN_GQ_VEC32_TAB,
    /* qwen38's decode step (qwen38_metal.h) */
    K_Q38_RMSNORM, K_Q38_EW, K_Q38_HC_MIX, K_Q38_HC_APPLY, K_Q38_DOT_F32_SEQ, K_Q38_ATTN_PREP, K_Q38_ATTN_SCORES,
    K_Q38_ATTN_SOFTMAX, K_Q38_ATTN_VALUES, K_Q38_ATTN_COMBINE,
    K_Q38_DN_CONV, K_Q38_DN_REC, K_Q38_PLE_GATE, K_Q38_PLE_CONV, K_Q38_IDX_PREP, K_Q38_QSA_POOL, K_Q38_QSA_SCORE,
    K_Q38_QSA_SELECT, K_Q38_DN_REC_TILE, K_Q38_DN_GNORM, K_Q38_ROUTE, K_Q38_EXPF, K_Q38_ROUTE_GUESS, K_COUNT
};
static const char *const q36_kernel_names[K_COUNT] = {
    "q36_rmsnorm", "q36_rmsnorm_fast", "q36_dot_i8", "q36_gate", "q36_add",
    "q36_dn_aux", "q36_dn_conv", "q36_dn_l2", "q36_dn_delta",
    "q36_attn_split", "q36_attn_rope", "q36_attn_kv", "q36_attn", "q36_attn_scores", "q36_attn_values",
    "q36_router_dot", "q36_router_softmax", "q36_router_select", "q36_silu_mul",
    "q36_shared_gate", "q36_scale_rows", "q36_expert_gate_up", "q36_expert_down", "q36_expert_sum",
    "q36_keepalive", "q36_dot_i8_mm", "q36_attn_qk", "q36_attn_softmax", "q36_attn_pv",
    "q36_expert_gate_up_mm", "q36_expert_down_mm", "q36_dn_scan", "q36_attn_weights",
    "q36_rmsnorm_row", "q36_router_softmax_row", "q36_router_select_row",
    "q36_shared_gate_row",
    "q36_dn_delta_row",
    "q36_attn_gqa_qk", "q36_attn_gqa_softmax", "q36_attn_gqa_pv", "q36_attn_gqa_reduce",
    "q36_dot_i8_vec4",
    "q36_dot_i8_r4_rows",
    "q36_dot_i8_vec4_rows",
    "q36_dot_i8_vec4_rows2", "q36_dot_i8_vec4_rows3", "q36_dot_i8_vec4_rows4",
    "q36_dot_i8_r8_rows2", "q36_dot_i8_r8_rows3", "q36_dot_i8_r8_rows4",
    "q36_attn_kv_half", "q36_attn_qk_half", "q36_attn_pv_half", "q36_attn_gqa_qk_half", "q36_attn_gqa_pv_half",
    "q36_attn_qk8", "q36_attn_qk8_half", "q36_attn_pv8", "q36_attn_pv8_half",
    "q36_rmsnorm_wide", "q36_router_softmax_fast", "q36_dn_chunk_gram", "q36_dn_chunk_inv", "q36_dn_chunk_uw",
    "q36_dn_chunk_step", "q36_dn_fold", "q36_dn_aux4", "q36_expert_gate_up_mm4", "q36_expert_down_mm4", "q36_dot_i8_r4",
    "q36_router_dot2",
    "q36_gq_dequant", "q36_dot_gq_exact", "q36_dot_gq_vec", "q36_dot_gq_mm", "q36_dot_f32", "q36_expert_gate_up_gq",
    "q36_expert_down_gq", "q36_expert_gate_up_gq_vec", "q36_expert_down_gq_vec", "q36_expert_gate_up_gq_mm",
    "q36_expert_down_gq_mm", "q36_dot_gq_row32", "q36_expert_gate_up_gq_vec32", "q36_expert_down_gq_vec16",
    "q36_expert_down_gq_vec32", "q36_expert_gate_up_gq_mm4", "q36_expert_down_gq_mm4",
    "q36_expert_gate_up_tab", "q36_expert_down_tab", "q36_expert_gate_up_gq_tab", "q36_expert_down_gq_tab",
    "q36_expert_gate_up_gq_vec_tab", "q36_expert_gate_up_gq_vec32_tab", "q36_expert_down_gq_vec_tab",
    "q36_expert_down_gq_vec16_tab", "q36_expert_down_gq_vec32_tab",
    "q38_rmsnorm", "q38_ew", "q38_hc_mix", "q38_hc_apply", "q38_dot_f32_seq", "q38_attn_prep", "q38_attn_scores",
    "q38_attn_softmax", "q38_attn_values", "q38_attn_combine",
    "q38_dn_conv", "q38_dn_rec", "q38_ple_gate", "q38_ple_conv", "q38_idx_prep", "q38_qsa_pool", "q38_qsa_score",
    "q38_qsa_select", "q38_dn_rec_tile", "q38_dn_gnorm", "q38_route", "q38_expf", "q38_route_guess",
};

static id<MTLDevice> g_device;
static id<MTLBuffer> g_dn_chunk_scratch;       /* q36_dn_chunk: eight prepared chunks */
static id<MTLBuffer> g_gq_table;               /* the GGUF decoders' values (q36_gq_table_fill) */
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pipe[K_COUNT];
static id<MTLCommandBuffer> g_batch;           /* open, not committed yet */
static id<MTLComputeCommandEncoder> g_encoder;
static id<MTLCommandBuffer> g_last;            /* last committed batch */
static id<MTLCommandBuffer> g_marks[4];        /* q36_gpu_mark's tickets */
static unsigned g_mark_next;
static atomic_int g_failed;                    /* a committed batch ended in error */
static int g_exact;                            /* QWEN36_METAL_EXACT=1: exact kernels everywhere */
/* Batches whose GPU time goes to a timer, up to the next sync. A fast prompt
 * layer commits up to about 260 (its windows, the shared expert, each group
 * of eight experts); past the limit a batch is not timed, and sync says so. */
#define Q36_TIMED_CAPACITY 512
static id<MTLCommandBuffer> g_timed[Q36_TIMED_CAPACITY];
static double *g_timed_ms[Q36_TIMED_CAPACITY];
static uint64_t g_timed_dropped;
static int g_ntimed;

struct q36_tensor {
    __strong id<MTLBuffer> buffer;
    size_t offset, bytes;
};

static char g_device_name[256] = "none";

/* The kernel library on device, compiled from the source built into this
 * object; nil after printing why it failed. */
static id<MTLLibrary> q36_compile(id<MTLDevice> device) {
    /* The kernels are written against IEEE float without fast-math
     * shortcuts; the fixed results of the exact kernels depend on it. */
    MTLCompileOptions *options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:q36_source]
                                                  options:options error:&error];
    if (!library)
        fprintf(stderr, "[qwen36-metal] kernel compilation failed: %s\n",
                error ? error.localizedDescription.UTF8String : "unknown error");
    return library;
}

const char *q36_gpu_default_device_name(void) {
    static char name[256];
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        snprintf(name, sizeof name, "%s", device ? device.name.UTF8String : "");
    }
    return name;
}

int q36_gpu_compile_check(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> library = device ? q36_compile(device) : nil;
        if (!library) return 0;
        for (int i = 0; i < K_COUNT; i++)
            if (![library newFunctionWithName:@(q36_kernel_names[i])]) {
                fprintf(stderr, "[qwen36-metal] kernel %s missing from the library\n", q36_kernel_names[i]);
                return 0;
            }
    }
    return 1;
}

/* The table of shaders/blockdec_table.h, in which metal/qwen36.metal's GGUF decoders find
 * kvalues_iq4nl (and the grids of the IQ types they will take), as bdtab_fill
 * (backend_vulkan.c) writes it from ggml_grids.h. No kernel here reads the block sizes or
 * vq2's books: they stay zero. */
_Static_assert(BDT_IQ4NL == 214, "metal/qwen36.metal's Q36_BDT_IQ4NL");
static void q36_gq_table_fill(uint32_t *t) {
    memset(t, 0, (size_t)BDT_WORDS * 4);
    for (int i = 0; i < 128; i++) t[BDT_KSIGNS + i] = GGML_KSIGNS_IQ2XS[i];
    for (int i = 0; i < 16; i++) {
        t[BDT_IQ4NL + i] = (uint32_t)(int32_t)GGML_KVALUES_IQ4NL[i];
        t[BDT_MXFP4 + i] = (uint32_t)(int32_t)GGML_KVALUES_MXFP4[i];
    }
    memcpy(t + BDT_IQ2XXS, GGML_IQ2XXS_GRID, sizeof GGML_IQ2XXS_GRID);
    memcpy(t + BDT_IQ2XS, GGML_IQ2XS_GRID, sizeof GGML_IQ2XS_GRID);
    memcpy(t + BDT_IQ2S, GGML_IQ2S_GRID, sizeof GGML_IQ2S_GRID);
    memcpy(t + BDT_IQ3XXS, GGML_IQ3XXS_GRID, sizeof GGML_IQ3XXS_GRID);
    memcpy(t + BDT_IQ3S, GGML_IQ3S_GRID, sizeof GGML_IQ3S_GRID);
    memcpy(t + BDT_IQ1S, GGML_IQ1S_GRID, sizeof GGML_IQ1S_GRID);
}
/* each grid fills the words up to the next offset, as backend_vulkan.c checks it for bdtab_fill */
_Static_assert(BDT_IQ2XS - BDT_IQ2XXS == sizeof GGML_IQ2XXS_GRID / 4 &&
               BDT_IQ2S - BDT_IQ2XS == sizeof GGML_IQ2XS_GRID / 4 &&
               BDT_IQ3XXS - BDT_IQ2S == sizeof GGML_IQ2S_GRID / 4 &&
               BDT_IQ3S - BDT_IQ3XXS == sizeof GGML_IQ3XXS_GRID / 4 &&
               BDT_IQ1S - BDT_IQ3S == sizeof GGML_IQ3S_GRID / 4 && BDT_VQ2 - BDT_IQ1S == sizeof GGML_IQ1S_GRID / 4,
               "shaders/blockdec_table.h does not match ggml_grids.h");

int q36_gpu_init(void) {
    if (g_device) return 1;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory) return 0;
        NSError *error = nil;
        id<MTLLibrary> library = q36_compile(device);
        if (!library) return 0;
        for (int i = 0; i < K_COUNT; i++) {
            id<MTLFunction> fn = [library newFunctionWithName:@(q36_kernel_names[i])];
            g_pipe[i] = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
            /* The SIMD reductions assume 32-lane groups. */
            if (!g_pipe[i] || g_pipe[i].threadExecutionWidth != 32) {
                fprintf(stderr, "[qwen36-metal] pipeline %s unavailable\n", q36_kernel_names[i]);
                for (int j = 0; j <= i; j++) g_pipe[j] = nil;
                return 0;
            }
        }
        g_queue = [device newCommandQueue];
        if (!g_queue) return 0;
        uint32_t *table = malloc((size_t)BDT_WORDS * 4);
        if (table) {
            q36_gq_table_fill(table);
            g_gq_table = [device newBufferWithBytes:table length:(NSUInteger)BDT_WORDS * 4
                                            options:MTLResourceStorageModeShared];
            free(table);
        }
        if (!g_gq_table) {
            g_queue = nil;
            return 0;
        }
        g_device = device;
        snprintf(g_device_name, sizeof g_device_name, "%s", device.name.UTF8String);
        const char *exact = getenv("QWEN36_METAL_EXACT");
        g_exact = exact && !strcmp(exact, "1");
    }
    return 1;
}

static void q36_keepalive_stop(void);

void q36_gpu_cleanup(void) {
    q36_gpu_sync();
    q36_keepalive_stop();
    @autoreleasepool {
        for (int i = 0; i < K_COUNT; i++) g_pipe[i] = nil;
        g_dn_chunk_scratch = nil;
        g_gq_table = nil;
        g_queue = nil;
        g_device = nil;
    }
    snprintf(g_device_name, sizeof g_device_name, "none");
}

void q36_gpu_set_exact(int on) { g_exact = on; }
int q36_gpu_is_exact(void) { return g_exact != 0; }

const char *q36_gpu_device_name(void) {
    return g_device_name;   /* copied at init: no autoreleased string for a C caller */
}

/* ---- tensors ---------------------------------------------------------- */

static q36_tensor *q36_tensor_make(id<MTLBuffer> buffer, size_t offset, size_t bytes) {
    q36_tensor *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->buffer = buffer;
    t->offset = offset;
    t->bytes = bytes;
    return t;
}

q36_tensor *q36_tensor_new(size_t bytes) {
    if (!g_device || !bytes) return NULL;
    /* C callers need not have an autorelease pool. The returned descriptor
     * takes its own strong buffer reference before framework temporaries are
     * drained; failed descriptor allocation releases the buffer in this pool. */
    @autoreleasepool {
        id<MTLBuffer> buffer = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer) return NULL;
        memset(buffer.contents, 0, bytes);
        return q36_tensor_make(buffer, 0, bytes);
    }
}

/* ---- pooled tensors: the expert cache's slots ---------------------------
 * A slot of the expert cache was a buffer of its own, and the kernel's part of
 * every batch the queue submits takes time in proportion to the buffers the
 * process holds, whether the batch reads them or not: 0.030 ms a batch with the
 * 1,213 slots of a 2 GiB cache, 0.127 ms with the 4,854 of an 8 GiB one, on an M1
 * Max, about 156 batches a decoded token (docs/experiments/
 * qwen36-graph-cache-32g-2026-11-28). The slots are now cut from heaps of
 * Q36_POOL_BYTES (37 slots of Qwen3.6-35B's 1.77 MB each; a heap is made when the
 * ones before it are full, so a small cache reserves one), and a cache of any
 * size is a few resources to the kernel. A
 * heap's buffers are untracked (MTLHeapDescriptor's default): nothing orders two
 * encoders by them, which the slots do not need, since the CPU writes a slot
 * while no batch reads it (the cache's leases) and the kernels only read it.
 * QWEN36_SLOT_HEAP=0 gives every slot its own buffer again. */
#define Q36_POOL_BYTES ((size_t)64 << 20)
static NSMutableArray<id<MTLHeap>> *g_pool;
static pthread_mutex_t g_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_pool_on = -1;
static id g_slot_residency;                     /* MTLResidencySet: q36_slot_table_commit */
static NSUInteger g_slot_heaps;                 /* the pool's heaps g_slot_residency holds */

q36_tensor *q36_tensor_new_pooled(size_t bytes) {
    if (!g_device || !bytes) return NULL;
    if (g_pool_on < 0) {
        const char *e = getenv("QWEN36_SLOT_HEAP");
        g_pool_on = !(e && *e == '0');
    }
    if (!g_pool_on) return q36_tensor_new(bytes);
    @autoreleasepool {
        const MTLResourceOptions options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buffer = nil;
        int grown = 0;
        pthread_mutex_lock(&g_pool_lock);
        if (!g_pool) g_pool = [NSMutableArray array];
        /* the newest heap first: the ones before it are full but for what was freed */
        for (NSInteger i = (NSInteger)g_pool.count - 1; i >= 0 && !buffer; i--)
            buffer = [g_pool[(NSUInteger)i] newBufferWithLength:bytes options:options];
        if (!buffer) {
            MTLSizeAndAlign need = [g_device heapBufferSizeAndAlignWithLength:bytes options:options];
            MTLHeapDescriptor *d = [MTLHeapDescriptor new];
            d.storageMode = MTLStorageModeShared;
            d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            d.size = need.size > Q36_POOL_BYTES ? need.size : Q36_POOL_BYTES;
            id<MTLHeap> heap = [g_device newHeapWithDescriptor:d];
            if (heap) {
                [g_pool addObject:heap];
                buffer = [heap newBufferWithLength:bytes options:options];
                grown = 1;
            }
        }
        pthread_mutex_unlock(&g_pool_lock);
        if (grown && g_slot_residency) q36_slot_table_commit();    /* the new heap resident with the others */
        if (!buffer) return q36_tensor_new(bytes);   /* no heap to be had: a buffer of its own */
        memset(buffer.contents, 0, bytes);
        return q36_tensor_make(buffer, 0, bytes);
    }
}

/* Whether a pooled tensor of `bytes` would be cut from a heap already resident for the queue (in the slot
 * table's residency set), with no new heap: one the batches committed before it could not read. */
int q36_pool_room(size_t bytes) {
    if (!g_device || !bytes || g_pool_on != 1) return 0;
    int room = 0;
    @autoreleasepool {
        const MTLResourceOptions options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        MTLSizeAndAlign need = [g_device heapBufferSizeAndAlignWithLength:bytes options:options];
        pthread_mutex_lock(&g_pool_lock);
        NSUInteger n = g_slot_residency ? g_slot_heaps : 0;
        for (NSUInteger i = 0; i < n && i < g_pool.count && !room; i++)
            room = [g_pool[i] maxAvailableSizeWithAlignment:need.align] >= need.size;
        pthread_mutex_unlock(&g_pool_lock);
    }
    return room;
}

q36_tensor *q36_tensor_wrap(void *data, size_t bytes) {
    size_t page = (size_t)getpagesize();
    if (!g_device || !data || !bytes || (uintptr_t)data % page || bytes % page) return NULL;
    @autoreleasepool {
        id<MTLBuffer> buffer = [g_device newBufferWithBytesNoCopy:data length:bytes
                                                          options:MTLResourceStorageModeShared deallocator:nil];
        if (!buffer) return NULL;
        return q36_tensor_make(buffer, 0, bytes);
    }
}

q36_tensor *q36_tensor_upload(const void *data, size_t bytes) {
    q36_tensor *t = q36_tensor_new(bytes);
    if (t && data) memcpy(q36_tensor_data(t), data, bytes);
    return t;
}

q36_tensor *q36_tensor_view(q36_tensor *base, size_t offset, size_t bytes) {
    if (!base || offset > base->bytes || bytes > base->bytes - offset) return NULL;
    return q36_tensor_make(base->buffer, base->offset + offset, bytes);
}

void q36_tensor_free(q36_tensor *t) {
    if (!t) return;
    @autoreleasepool { t->buffer = nil; }   /* C callers need not have an autorelease pool */
    free(t);
}

void *q36_tensor_data(q36_tensor *t) {
    return t ? (char *)t->buffer.contents + t->offset : NULL;
}

size_t q36_tensor_bytes(const q36_tensor *t) {
    return t ? t->bytes : 0;
}

/* ---- file mappings ------------------------------------------------------ */

#define Q36_MAX_WINDOWS 1024
#define Q36_WINDOW_BYTES ((size_t)64 << 20)

struct q36_map {
    const char *base;
    size_t bytes, extent, page;
    int count;
    size_t offset[Q36_MAX_WINDOWS], length[Q36_MAX_WINDOWS];
    __strong id<MTLBuffer> window[Q36_MAX_WINDOWS];
};

q36_map *q36_map_new(const void *base, size_t bytes) {
    long page = sysconf(_SC_PAGESIZE);
    if (!g_device || !base || !bytes || page <= 0 || ((uintptr_t)base % (size_t)page)) return NULL;
    q36_map *m = calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->base = base;
    m->bytes = bytes;
    m->page = (size_t)page;
    m->extent = (bytes + m->page - 1) & ~(m->page - 1);
    return m;
}

/* A new window, [begin, end) of the mapping, and the view at offset in it. */
static q36_tensor *q36_map_window(q36_map *m, size_t begin, size_t end, size_t offset, size_t bytes) {
    if (end - begin > (size_t)g_device.maxBufferLength) return NULL;
    id<MTLBuffer> window = [g_device newBufferWithBytesNoCopy:(void *)(m->base + begin) length:end - begin
                                                      options:MTLResourceStorageModeShared deallocator:nil];
    if (!window) return NULL;
    m->offset[m->count] = begin;
    m->length[m->count] = end - begin;
    m->window[m->count] = window;
    m->count++;
    return q36_tensor_make(window, offset - begin, bytes);
}

/* Windows start on multiples of half their size, so any tensor up to 32 MiB
 * fits in one of them; a larger tensor gets a window of its own. */
q36_tensor *q36_map_view(q36_map *m, size_t offset, size_t bytes) {
    if (!m || !bytes || offset > m->bytes || bytes > m->bytes - offset) return NULL;
    for (int i = 0; i < m->count; i++) {
        if (offset >= m->offset[i] && offset - m->offset[i] <= m->length[i] &&
            bytes <= m->length[i] - (offset - m->offset[i]))
            return q36_tensor_make(m->window[i], offset - m->offset[i], bytes);
    }
    if (m->count == Q36_MAX_WINDOWS) return NULL;
    size_t cap = ((size_t)g_device.maxBufferLength < Q36_WINDOW_BYTES ?
                  (size_t)g_device.maxBufferLength : Q36_WINDOW_BYTES) & ~(m->page - 1);
    size_t stride = (cap / 2) & ~(m->page - 1);
    if (stride < m->page) stride = m->page;
    size_t begin = offset / stride * stride;
    size_t end = begin + cap < m->extent ? begin + cap : m->extent;
    if (bytes > end - offset) {
        begin = offset & ~(m->page - 1);
        end = (offset + bytes + m->page - 1) & ~(m->page - 1);
    }
    return q36_map_window(m, begin, end, offset, bytes);
}

q36_tensor *q36_map_view_own(q36_map *m, size_t offset, size_t bytes) {
    if (!m || !bytes || offset > m->bytes || bytes > m->bytes - offset || m->count == Q36_MAX_WINDOWS) return NULL;
    return q36_map_window(m, offset & ~(m->page - 1), (offset + bytes + m->page - 1) & ~(m->page - 1), offset, bytes);
}

void q36_map_free(q36_map *m) {
    if (!m) return;
    for (int i = 0; i < m->count; i++) m->window[i] = nil;
    free(m);
}

/* ---- the command batch -------------------------------------------------- */

/* One serial encoder per batch: each dispatch sees the results of the ones
 * encoded before it, so no explicit barriers are needed. */
static int g_concurrent;                        /* q36_gpu_concurrent */

/* The gate: two uints every encoder binds at buffer 30. The kernels a decode step uses
 * (q36_gated) return at once while the first is not zero. A decode step encoded ahead of
 * its routers' answers (qwen36_graph.h's chain) sets it from a kernel, q36_expert_*_tab on
 * a choice whose expert is not in the table, with the layer in the second: everything the
 * step encoded after that does nothing, so the state is as the layer that missed left it
 * and the CPU takes the step up from there. Zero at all other times.
 *
 * In a gate scope (q36_gpu_gate_scope) a kernel without the check must not be encoded: it
 * would run after a miss. q36_gpu_gate_violation names the first one that was. */
static q36_tensor *g_gate;
static int g_gate_scope, g_gate_violation;
static unsigned char g_gated[K_COUNT];
static const char *const q36_gated[] = {
    "q36_add", "q36_attn_gqa_pv", "q36_attn_gqa_pv_half", "q36_attn_gqa_qk", "q36_attn_gqa_qk_half",
    "q36_attn_gqa_reduce", "q36_attn_gqa_softmax", "q36_attn_kv", "q36_attn_kv_half", "q36_attn_rope",
    "q36_attn_split", "q36_attn_scores", "q36_attn_values", "q36_attn_weights", "q36_dn_aux", "q36_dn_conv",
    "q36_dn_l2", "q36_dn_scan", "q36_dn_delta_row", "q36_dot_f32", "q36_dot_gq_exact", "q36_dot_gq_row32",
    "q36_dot_gq_vec", "q36_dot_i8_vec4", "q36_dot_i8_r4", "q36_expert_down_gq_tab", "q36_expert_down_gq_vec_tab",
    "q36_expert_down_gq_vec16_tab", "q36_expert_down_gq_vec32_tab", "q36_expert_down_tab",
    "q36_expert_gate_up_gq_tab", "q36_expert_gate_up_gq_vec_tab", "q36_expert_gate_up_gq_vec32_tab",
    "q36_expert_gate_up_tab", "q36_expert_sum", "q36_gate", "q36_rmsnorm_fast", "q36_rmsnorm_wide", "q36_rmsnorm",
    "q36_rmsnorm_row", "q36_router_select_row", "q36_router_softmax_fast", "q36_router_softmax_row",
    "q36_router_dot", "q36_router_dot2", "q36_scale_rows", "q36_shared_gate_row", "q36_silu_mul",
    /* the int8 trunk's kernels of a verify's rows, and qwen38's (qwen38_metal.h's steps ahead of their routers) */
    "q36_dot_i8", "q36_dot_i8_r4_rows", "q36_dot_i8_vec4_rows", "q36_dot_i8_vec4_rows2", "q36_dot_i8_vec4_rows3",
    "q36_dot_i8_vec4_rows4", "q36_dot_i8_r8_rows2", "q36_dot_i8_r8_rows3", "q36_dot_i8_r8_rows4",
    "q38_rmsnorm", "q38_ew", "q38_hc_mix", "q38_hc_apply", "q38_dot_f32_seq", "q38_attn_prep", "q38_attn_scores",
    "q38_attn_softmax", "q38_attn_values", "q38_attn_combine", "q38_dn_conv", "q38_dn_rec", "q38_ple_gate",
    "q38_ple_conv", "q38_idx_prep", "q38_qsa_pool", "q38_qsa_score", "q38_qsa_select", "q38_dn_rec_tile",
    "q38_dn_gnorm", "q38_route", "q38_expf", "q38_route_guess",
};

q36_tensor *q36_gpu_gate(void) {
    if (!g_gate && g_device) {
        g_gate = q36_tensor_new(8);
        if (g_gate) memset(q36_tensor_data(g_gate), 0, 8);
        for (size_t i = 0; i < sizeof q36_gated / sizeof *q36_gated; i++)
            for (int k = 0; k < K_COUNT; k++)
                if (!strcmp(q36_gated[i], q36_kernel_names[k])) g_gated[k] = 1;
    }
    return g_gate;
}
void q36_gpu_gate_scope(int on) { g_gate_scope = on; }
const char *q36_gpu_gate_violation(void) {
    return g_gate_violation ? q36_kernel_names[g_gate_violation - 1] : NULL;
}

/* QWEN36_KERNEL_PROFILE=1 (a measurement, docs/research/qwen36-metal-gpu-time.md): every
 * dispatch gets an encoder of its own whose start and end the GPU timestamps, and the
 * totals by kernel go to stderr at exit. The dispatches of a step then run one after the
 * other, so the step is slower than without it; the results are the same. */
#define Q36_KP_PER_BATCH 2048
#define Q36_KP_PENDING 4                        /* batches waiting to be read; macOS allows few sample buffers */
#define Q36_KP_BUFS 8                           /* sample buffers a batch, Q36_KP_PER_BATCH dispatches each */
typedef struct {
    id<MTLCommandBuffer> cb;
    id<MTLCounterSampleBuffer> buf[Q36_KP_BUFS];
    int n;
    short kernel[Q36_KP_BUFS * Q36_KP_PER_BATCH];
} q36_kp_batch;
static int g_kp_on = -1, g_kp_n, g_kp_npending;
static id<MTLCounterSet> g_kp_set;
static id<MTLFence> g_kp_fence;                 /* the encoders run in order: the cache's heaps are untracked */
static id<MTLCounterSampleBuffer> g_kp_buf[Q36_KP_BUFS];
static short g_kp_kernel[Q36_KP_BUFS * Q36_KP_PER_BATCH];
static q36_kp_batch g_kp_pending[Q36_KP_PENDING];
static id<MTLCounterSampleBuffer> g_kp_free[(Q36_KP_PENDING + 1) * Q36_KP_BUFS];
static int g_kp_nfree;
static double g_kp_s[K_COUNT], g_kp_batch_s, g_kp_span_s;
static uint64_t g_kp_count[K_COUNT], g_kp_batches;
int q36_gpu_flush(void);
static void q36_end_encoder(void) {
    if (!g_encoder) return;
    if (g_kp_on > 0) [g_encoder updateFence:g_kp_fence];
    [g_encoder endEncoding];
    g_encoder = nil;
}
static void q36_kp_collect(void) {
    for (int b = 0; b < g_kp_npending; b++) {
        q36_kp_batch *p = &g_kp_pending[b];
        [p->cb waitUntilCompleted];
        /* The timestamps' unit is the GPU's own: scaled by the batch's span in seconds. */
        uint64_t lo = UINT64_MAX, hi = 0;
        const MTLCounterResultTimestamp *t[Q36_KP_BUFS] = {0};
        NSData *keep[Q36_KP_BUFS] = {0};
        for (int j = 0; j * Q36_KP_PER_BATCH < p->n; j++) {
            const int n = p->n - j * Q36_KP_PER_BATCH < Q36_KP_PER_BATCH ? p->n - j * Q36_KP_PER_BATCH : Q36_KP_PER_BATCH;
            keep[j] = [p->buf[j] resolveCounterRange:NSMakeRange(0, (NSUInteger)n * 2)];
            t[j] = keep[j] ? (const MTLCounterResultTimestamp *)keep[j].bytes : NULL;
            for (int i = 0; t[j] && i < 2 * n; i++) {
                if (t[j][i].timestamp == MTLCounterErrorValue) continue;
                if (t[j][i].timestamp < lo) lo = t[j][i].timestamp;
                if (t[j][i].timestamp > hi) hi = t[j][i].timestamp;
            }
        }
        const double span = p->cb.GPUEndTime - p->cb.GPUStartTime;
        const double unit = hi > lo ? span / (double)(hi - lo) : 0;
        for (int i = 0; i < p->n; i++) {
            const MTLCounterResultTimestamp *u = t[i / Q36_KP_PER_BATCH];
            if (!u) continue;
            const int k = i % Q36_KP_PER_BATCH;
            const uint64_t s = u[2 * k].timestamp, e = u[2 * k + 1].timestamp;
            if (s == MTLCounterErrorValue || e == MTLCounterErrorValue || e < s) continue;
            g_kp_s[p->kernel[i]] += (double)(e - s) * unit;
            g_kp_count[p->kernel[i]]++;
        }
        if (hi > lo) g_kp_span_s += unit * (double)(hi - lo);
        g_kp_batch_s += span;
        g_kp_batches++;
        p->cb = nil;
        for (int j = 0; j < Q36_KP_BUFS; j++)
            if (p->buf[j]) { g_kp_free[g_kp_nfree++] = p->buf[j]; p->buf[j] = nil; }
    }
    g_kp_npending = 0;
}
static void q36_kp_report(void) {
    q36_gpu_flush();
    q36_kp_collect();
    double sum = 0;
    uint64_t n = 0;
    for (int k = 0; k < K_COUNT; k++) { sum += g_kp_s[k]; n += g_kp_count[k]; }
    fprintf(stderr, "[kernel-profile] %llu batches, GPU %.1f ms, %llu dispatches, inside them %.1f ms\n",
            (unsigned long long)g_kp_batches, g_kp_batch_s * 1e3, (unsigned long long)n, sum * 1e3);
    for (;;) {
        int best = -1;
        for (int k = 0; k < K_COUNT; k++)
            if (g_kp_count[k] && (best < 0 || g_kp_s[k] > g_kp_s[best])) best = k;
        if (best < 0) break;
        fprintf(stderr, "[kernel-profile] %-34s %9llu dispatches %10.2f ms %7.2f us each %5.1f%%\n",
                q36_kernel_names[best], (unsigned long long)g_kp_count[best], g_kp_s[best] * 1e3,
                g_kp_s[best] * 1e6 / (double)g_kp_count[best], sum > 0 ? 100.0 * g_kp_s[best] / sum : 0);
        g_kp_count[best] = 0;
    }
}
static int q36_kp_enabled(void) {
    if (g_kp_on < 0) {
        const char *e = getenv("QWEN36_KERNEL_PROFILE");
        g_kp_on = 0;
        if (e && atoi(e) > 0 && g_device) {
            if (![g_device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
                fprintf(stderr, "[kernel-profile] off: this GPU samples no timestamps at an encoder's boundaries\n");
            else {
                for (id<MTLCounterSet> s in g_device.counterSets)
                    if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) g_kp_set = s;
                if (!g_kp_set) fprintf(stderr, "[kernel-profile] off: no timestamp counter set\n");
                else {
                    g_kp_fence = [g_device newFence];
                    g_kp_on = 1;
                    atexit(q36_kp_report);
                    fprintf(stderr, "[kernel-profile] on: a dispatch an encoder, timed by the GPU\n");
                }
            }
        }
    }
    return g_kp_on;
}
static void q36_kp_hand_off(id<MTLCommandBuffer> cb) {
    if (!g_kp_n) return;
    if (g_kp_npending == Q36_KP_PENDING) q36_kp_collect();
    q36_kp_batch *p = &g_kp_pending[g_kp_npending++];
    p->cb = cb;
    for (int j = 0; j < Q36_KP_BUFS; j++) { p->buf[j] = g_kp_buf[j]; g_kp_buf[j] = nil; }
    p->n = g_kp_n;
    memcpy(p->kernel, g_kp_kernel, sizeof(short) * (size_t)g_kp_n);
    g_kp_n = 0;
}
static id<MTLComputeCommandEncoder> q36_kp_encoder(int kernel) {
    q36_end_encoder();
    if (g_kp_n == Q36_KP_BUFS * Q36_KP_PER_BATCH) {
        fprintf(stderr, "[kernel-profile] a batch of more than %d dispatches\n", Q36_KP_BUFS * Q36_KP_PER_BATCH);
        exit(1);
    }
    if (!g_batch) g_batch = [g_queue commandBuffer];
    const int j = g_kp_n / Q36_KP_PER_BATCH, k = g_kp_n % Q36_KP_PER_BATCH;
    if (!g_kp_buf[j] && g_kp_nfree) g_kp_buf[j] = g_kp_free[--g_kp_nfree];
    if (!g_kp_buf[j] && g_kp_npending) { q36_kp_collect(); g_kp_buf[j] = g_kp_free[--g_kp_nfree]; }
    if (!g_kp_buf[j]) {
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = g_kp_set;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = 2 * Q36_KP_PER_BATCH;
        NSError *err = nil;
        g_kp_buf[j] = [g_device newCounterSampleBufferWithDescriptor:d error:&err];
        if (!g_kp_buf[j]) {
            fprintf(stderr, "[kernel-profile] no sample buffer: %s\n", err.localizedDescription.UTF8String);
            exit(1);
        }
    }
    MTLComputePassDescriptor *pass = [MTLComputePassDescriptor computePassDescriptor];
    pass.dispatchType = g_concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
    pass.sampleBufferAttachments[0].sampleBuffer = g_kp_buf[j];
    pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)(2 * k);
    pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(2 * k + 1);
    g_kp_kernel[g_kp_n++] = (short)kernel;
    id<MTLComputeCommandEncoder> e = [g_batch computeCommandEncoderWithDescriptor:pass];
    [e waitForFence:g_kp_fence];
    return e;
}

static id<MTLComputeCommandEncoder> q36_encoder(int kernel) {
    if (q36_kp_enabled()) {
        g_encoder = q36_kp_encoder(kernel);
        q36_tensor *gate = q36_gpu_gate();
        if (gate) [g_encoder setBuffer:gate->buffer offset:gate->offset atIndex:30];
    } else if (!g_encoder) {
        if (!g_batch) g_batch = [g_queue commandBuffer];
        g_encoder = [g_batch computeCommandEncoderWithDispatchType:g_concurrent ? MTLDispatchTypeConcurrent
                                                                                : MTLDispatchTypeSerial];
        q36_tensor *gate = q36_gpu_gate();
        if (gate) [g_encoder setBuffer:gate->buffer offset:gate->offset atIndex:30];
    }
    if (g_gate_scope && !g_gated[kernel] && !g_gate_violation) g_gate_violation = kernel + 1;
    [g_encoder setComputePipelineState:g_pipe[kernel]];
    return g_encoder;
}

void q36_gpu_concurrent(int on) {
    on = on != 0;
    if (on == g_concurrent) return;
    q36_end_encoder();                          /* encoders of one batch run in order */
    g_concurrent = on;
}

void q36_gpu_barrier(void) {
    if (g_encoder && g_concurrent) [g_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

/* QWEN36_WAIT_STATS=1 (an experiment's measurement, docs/experiments/
 * qwen36-decode-wait-2026-11-29): every batch committed is kept until the next sync,
 * which adds up what the GPU itself reports for it (its time on the GPU and the
 * kernel's time scheduling it) and how long the CPU stood in the wait. */
#define Q36_WS_CAP 8192
static int g_ws_on = -1, g_ws_n;
static id<MTLCommandBuffer> g_ws[Q36_WS_CAP];
static Q36WaitStats g_ws_sum;
static double q36_ws_now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static int q36_ws_enabled(void) {
    if (g_ws_on < 0) { const char *e = getenv("QWEN36_WAIT_STATS"); g_ws_on = e && atoi(e) != 0; }
    return g_ws_on;
}
static void q36_ws_collect(void) {
    for (int i = 0; i < g_ws_n; i++) {
        [g_ws[i] waitUntilCompleted];
        g_ws_sum.gpu_s += g_ws[i].GPUEndTime - g_ws[i].GPUStartTime;
        g_ws_sum.kernel_s += g_ws[i].kernelEndTime - g_ws[i].kernelStartTime;
        g_ws[i] = nil;
    }
    g_ws_n = 0;
}
void q36_gpu_wait_stats(Q36WaitStats *out) { *out = g_ws_sum; }

int q36_gpu_flush(void) {
    q36_end_encoder();
    if (g_batch) {
        [g_batch addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (cb.status == MTLCommandBufferStatusError) atomic_store(&g_failed, 1);
        }];
        [g_batch commit];
        if (g_kp_on > 0) q36_kp_hand_off(g_batch);
        g_last = g_batch;
        if (q36_ws_enabled()) {
            if (g_ws_n == Q36_WS_CAP) q36_ws_collect();
            g_ws[g_ws_n++] = g_batch;
            g_ws_sum.batches++;
        }
        g_batch = nil;
    }
    return !atomic_load(&g_failed);
}

/* The GPU reports when it started and finished each batch: the time is
 * measured without waiting for anything, and read at the next sync. */
int q36_gpu_flush_timed(double *ms) {
    if (g_batch) {
        if (g_ntimed < Q36_TIMED_CAPACITY) {
            g_timed[g_ntimed] = g_batch;
            g_timed_ms[g_ntimed++] = ms;
        } else g_timed_dropped++;
    }
    return q36_gpu_flush();
}

int q36_gpu_mark(void) {
    if (!q36_gpu_flush()) return 0;
    unsigned t = g_mark_next++ % 4;
    g_marks[t] = g_last;
    return (int)t + 1;
}

int q36_gpu_wait_mark(int mark) {
    if (mark < 1 || mark > 4) return 0;
    @autoreleasepool {
        if (g_marks[mark - 1]) {
            const double t0 = q36_ws_enabled() ? q36_ws_now() : 0;
            [g_marks[mark - 1] waitUntilCompleted];
            if (q36_ws_enabled()) { g_ws_sum.wait_s += q36_ws_now() - t0; g_ws_sum.waits++; }
            g_marks[mark - 1] = nil;
        }
    }
    return !atomic_load(&g_failed);
}

/* A queue runs its batches in order: waiting for the last one waits for all. */
int q36_gpu_sync(void) {
    @autoreleasepool {
        q36_gpu_flush();
        if (g_last) {
            const double t0 = q36_ws_enabled() ? q36_ws_now() : 0;
            [g_last waitUntilCompleted];
            if (q36_ws_enabled()) { g_ws_sum.wait_s += q36_ws_now() - t0; g_ws_sum.waits++; }
            g_last = nil;
        }
        if (g_ws_n) q36_ws_collect();
        for (int i = 0; i < g_ntimed; i++) {
            [g_timed[i] waitUntilCompleted];
            *g_timed_ms[i] += (g_timed[i].GPUEndTime - g_timed[i].GPUStartTime) * 1e3;
            g_timed[i] = nil;
        }
        g_ntimed = 0;
        if (g_timed_dropped) {
            fprintf(stderr, "[qwen36-metal] COLI_TIMERS: %llu batches not timed (more than %d before a sync)\n",
                    (unsigned long long)g_timed_dropped, Q36_TIMED_CAPACITY);
            g_timed_dropped = 0;
        }
    }
    return !atomic_load(&g_failed);
}

/* ---- keep-alive ----------------------------------------------------------- */

/* Decode stops the GPU at every layer (the choices go to the CPU, experts
 * come from disk) and the power manager takes those gaps for idleness: the
 * clocks drop and the same kernels run up to half as fast as alone. While
 * decode runs, a thread keeps one threadgroup of q36_keepalive going on a
 * second queue, as ds4 does for its tensor-parallel decode; it sleeps once
 * the deadline passes. QWEN36_METAL_KEEPALIVE=0 turns it off, to measure. */
/* About 0.1 ms per dispatch on an M1. The engine's batches can wait behind a
 * dispatch of the other queue: with 3 ms dispatches that cost 95 ms per token,
 * at 0.1 ms nothing measurable, and the clocks stay up as well. */
#define Q36_KEEPALIVE_ITERS 3000u
static pthread_mutex_t g_ka_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_ka_wake = PTHREAD_COND_INITIALIZER;
static pthread_t g_ka_thread;
static id<MTLCommandQueue> g_ka_queue;
static id<MTLBuffer> g_ka_buffer;
static int g_ka_state, g_ka_stop;               /* state: 0 not started, 1 running, -1 off */
static uint64_t g_ka_runs;                      /* dispatches completed, under g_ka_mutex */
static double g_ka_until;                       /* monotonic seconds */

static double q36_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void *q36_keepalive_thread(void *arg) {
    (void)arg;
    const uint32_t iters = Q36_KEEPALIVE_ITERS;
    pthread_mutex_lock(&g_ka_mutex);
    for (;;) {
        while (!g_ka_stop && q36_now() >= g_ka_until) pthread_cond_wait(&g_ka_wake, &g_ka_mutex);
        if (g_ka_stop) break;
        pthread_mutex_unlock(&g_ka_mutex);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_ka_queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:g_pipe[K_KEEPALIVE]];
            [e setBuffer:g_ka_buffer offset:0 atIndex:0];
            [e setBytes:&iters length:sizeof(iters) atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        pthread_mutex_lock(&g_ka_mutex);
        g_ka_runs++;
    }
    pthread_mutex_unlock(&g_ka_mutex);
    return NULL;
}

void q36_gpu_keepalive(double seconds) {
    if (!g_device) return;
    pthread_mutex_lock(&g_ka_mutex);
    if (!g_ka_state) {
        const char *off = getenv("QWEN36_METAL_KEEPALIVE");
        g_ka_state = -1;
        if (!off || strcmp(off, "0")) {
            @autoreleasepool {
                g_ka_queue = [g_device newCommandQueue];
                g_ka_buffer = [g_device newBufferWithLength:256 * sizeof(float) options:MTLResourceStorageModeShared];
            }
            if (g_ka_queue && g_ka_buffer && !pthread_create(&g_ka_thread, NULL, q36_keepalive_thread, NULL))
                g_ka_state = 1;
        }
    }
    g_ka_until = seconds > 0 ? q36_now() + seconds : 0;
    pthread_cond_signal(&g_ka_wake);
    pthread_mutex_unlock(&g_ka_mutex);
}

uint64_t q36_gpu_keepalive_runs(void) {
    pthread_mutex_lock(&g_ka_mutex);
    uint64_t n = g_ka_runs;
    pthread_mutex_unlock(&g_ka_mutex);
    return n;
}

static void q36_keepalive_stop(void) {
    pthread_mutex_lock(&g_ka_mutex);
    int running = g_ka_state == 1;
    g_ka_stop = 1;
    pthread_cond_signal(&g_ka_wake);
    pthread_mutex_unlock(&g_ka_mutex);
    if (running) pthread_join(g_ka_thread, NULL);
    g_ka_state = g_ka_stop = 0;
    @autoreleasepool {
        g_ka_queue = nil;
        g_ka_buffer = nil;
    }
}

/* ---- wrappers ------------------------------------------------------------- */

static int q36_fits(const q36_tensor *t, uint64_t bytes) {
    return t && bytes <= t->bytes;
}

static void q36_bind(id<MTLComputeCommandEncoder> e, q36_tensor *t, NSUInteger index) {
    [e setBuffer:t->buffer offset:t->offset atIndex:index];
}

static void q36_bind_at(id<MTLComputeCommandEncoder> e, q36_tensor *t, uint64_t skip, NSUInteger index) {
    [e setBuffer:t->buffer offset:t->offset + skip atIndex:index];
}

static void q36_threads(id<MTLComputeCommandEncoder> e, uint64_t n) {
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 64 ? n : 64, 1, 1)];
}

static void q36_groups(id<MTLComputeCommandEncoder> e, uint64_t x, uint64_t y) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static q36_state_args q36_state(const q36_shape *s) {
    return (q36_state_args){
        (uint32_t)s->rows, (uint32_t)s->hidden, (uint32_t)s->q_heads, (uint32_t)s->kv_heads,
        (uint32_t)s->head_dim, (uint32_t)s->q_head_dim, (uint32_t)s->rotary, 0,
        (uint32_t)s->v_heads, (uint32_t)s->k_heads, (uint32_t)s->k_dim, (uint32_t)s->v_dim,
        (uint32_t)s->conv_kernel, (uint32_t)s->conv_dim, (uint32_t)s->pos, (uint32_t)s->cap,
        s->snap > 0 ? (uint32_t)s->snap - 1 : ~0u, 1, s->tiled ? 1u : 0u, s->a_direct ? 1u : 0u};
}

#define F4 (uint64_t)sizeof(float)
/* Batches of at most Q36_ROW_ROWS rows (generation) run the norm, the router's
 * softmax and top-k and the shared gate as one threadgroup per row (the *_row
 * kernels: the same bits, loads in parallel); vectors up to Q36_ROW_MAX floats. */
#define Q36_ROW_ROWS 8
#define Q36_ROW_MAX 4096
static void q36_rows(id<MTLComputeCommandEncoder> e, uint64_t rows) {
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

int q36_rmsnorm(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int dim, float eps, int plain) {
    if (rows < 1 || dim < 1 || !q36_fits(x, (uint64_t)rows * dim * F4) ||
        !q36_fits(y, (uint64_t)rows * dim * F4) || !q36_fits(w, (uint64_t)dim * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)dim, 0, plain ? 1u : 0u, eps, 0, 0, 0};
        /* The FAST kernel supports every positive dimension, including tails.
         * Keep the original exact selection as a fallback and for exact mode. */
        int fast = !g_exact && g_pipe[K_RMSNORM_FAST].maxTotalThreadsPerThreadgroup >= 32;
        int row = rows <= Q36_ROW_ROWS && dim <= Q36_ROW_MAX;
        /* a few long rows (decode): a threadgroup per row; many rows: a SIMD group each */
        int wide = fast && rows <= Q36_ROW_ROWS && dim >= 1024 && dim % 4 == 0 && (x->offset | y->offset) % 16 == 0 &&
                   g_pipe[K_RMSNORM_WIDE].maxTotalThreadsPerThreadgroup >= 256;
        id<MTLComputeCommandEncoder> e = q36_encoder(wide ? K_RMSNORM_WIDE : fast ? K_RMSNORM_FAST :
                                                     (row ? K_RMSNORM_ROW : K_RMSNORM));
        q36_bind(e, x, 0); q36_bind(e, w, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (wide) q36_rows(e, (uint64_t)rows);
        else if (fast) q36_groups(e, (uint64_t)rows, 1);
        else if (row) q36_rows(e, (uint64_t)rows);
        else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_dot_i8(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    if (rows < 1 || in < 1 || out < 1 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, 0};
        if (!g_exact && rows > 8 && out % 32 == 0 && in % 32 == 0 && x->offset % 16 == 0 && y->offset % 8 == 0) {
            /* prompt batches: the matrix units, not bit-identical (q36_dot_i8_mm) */
            id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_I8_MM);
            if (!e) return 0;
            q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
            [e setBytes:&a length:sizeof(a) atIndex:4];
            [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        int vector = !g_exact && in % 4 == 0, four = !vector && out % 4 == 0;
        if (rows >= 2 && rows <= 8 && (vector || four)) {
            /* a small batch (a speculative verify): each weight read once for every row, each row's bits as
             * in the one-row kernel; up to 4 rows with 4 (fast) or 8 (exact) outputs per SIMD group */
            int per = rows > 4 ? (four ? 4 : 1) : vector ? (out % 4 ? 1 : 4) : (out % 8 ? 4 : 8);
            int k = per == 4 && vector ? K_DOT_I8_VEC4_ROWS2 + rows - 2 : per == 8 ? K_DOT_I8_R8_ROWS2 + rows - 2
                    : vector ? K_DOT_I8_VEC4_ROWS : K_DOT_I8_R4_ROWS;
            id<MTLComputeCommandEncoder> e = q36_encoder(k);
            if (!e) return 0;
            q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
            [e setBytes:&a length:sizeof(a) atIndex:4];
            q36_groups(e, (uint64_t)out / per, 1);
            return 1;
        }
        id<MTLComputeCommandEncoder> e = q36_encoder(vector ? K_DOT_I8_VEC4 : four ? K_DOT_I8_R4 : K_DOT_I8);
        if (!e) return 0;
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q36_groups(e, (uint64_t)rows * out / (four ? 4 : 1), 1);
    }
    return 1;
}

int q36_dot_i8_heads(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out, int group,
                     int stride) {
    /* the weight rows the outputs take: up to the last head's part */
    uint64_t wrows = group > 0 && out % group == 0 ? (uint64_t)(out / group - 1) * stride + group : 0;
    if (g_exact || rows <= 8 || in < 32 || in % 32 || out < 32 || out % 32 || group < 32 || group % 32 || out % group ||
        stride < group || x->offset % 16 || y->offset % 8 || !q36_fits(q, wrows * in) || !q36_fits(sc, wrows * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, (uint32_t)group, (uint32_t)stride, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_I8_MM);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return 1;
}

int q36_dot_i8_cols(q36_tensor *y, int ldy, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    if (g_exact || rows <= 8 || in < 32 || in % 32 || out < 32 || out % 32 || ldy < out || ldy % 2 || x->offset % 16 ||
        y->offset % 8 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, ((uint64_t)(rows - 1) * ldy + out) * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, (uint32_t)ldy};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_I8_MM);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return 1;
}

int q36_gate(q36_tensor *y, q36_tensor *x, q36_tensor *z, int n, int silu) {
    if (n < 1 || !q36_fits(x, n * F4) || !q36_fits(z, n * F4) || !q36_fits(y, n * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {(uint32_t)n, 0, 0, 0, silu ? 1u : 0u, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_GATE);
        q36_bind(e, x, 0); q36_bind(e, z, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}

int q36_add(q36_tensor *y, q36_tensor *x, q36_tensor *r, int n) {
    if (n < 1 || !q36_fits(x, n * F4) || !q36_fits(r, n * F4) || !q36_fits(y, n * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {(uint32_t)n, 0, 0, 0, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ADD);
        q36_bind(e, x, 0); q36_bind(e, r, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}

int q36_dn_aux(q36_tensor *decay, q36_tensor *beta, q36_tensor *x, q36_tensor *a, q36_tensor *b,
               q36_tensor *alog, q36_tensor *dt, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, vh = (uint64_t)s->v_heads, H = (uint64_t)s->hidden;
    if (!rows || !vh || !q36_fits(x, rows * H * F4) || !q36_fits(a, vh * H * F4) || !q36_fits(b, vh * H * F4) ||
        !q36_fits(alog, vh * F4) || !q36_fits(dt, vh * F4) || !q36_fits(decay, rows * vh * F4) ||
        !q36_fits(beta, rows * vh * F4)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        /* batches of 4 rows or more: 4 rows per SIMD group, the same bits (q36_dn_aux4) */
        int four = rows >= 4;
        id<MTLComputeCommandEncoder> e = q36_encoder(four ? K_DN_AUX4 : K_DN_AUX);
        q36_bind(e, x, 0); q36_bind(e, a, 1); q36_bind(e, b, 2); q36_bind(e, alog, 3);
        q36_bind(e, dt, 4); q36_bind(e, decay, 5); q36_bind(e, beta, 6);
        [e setBytes:&p length:sizeof(p) atIndex:7];
        q36_groups(e, four ? (rows + 3) / 4 * vh : rows * vh, 1);
    }
    return 1;
}

int q36_dn_conv(q36_tensor *y, q36_tensor *ring, q36_tensor *x, q36_tensor *w, q36_tensor *snap,
                const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, cd = (uint64_t)s->conv_dim, ck = (uint64_t)s->conv_kernel;
    if (!rows || !cd || ck < 2 || !q36_fits(x, rows * cd * F4) || !q36_fits(w, cd * ck * F4) ||
        !q36_fits(ring, cd * (ck - 1) * F4) || !q36_fits(y, rows * cd * F4) || s->snap < 0 ||
        (uint64_t)s->snap > rows || (s->snap && !q36_fits(snap, cd * (ck - 1) * F4))) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_CONV);
        q36_bind(e, x, 0); q36_bind(e, w, 1); q36_bind(e, ring, 2); q36_bind(e, y, 3);
        [e setBytes:&p length:sizeof(p) atIndex:4];
        q36_bind(e, s->snap ? snap : ring, 5);
        q36_threads(e, cd);
    }
    return 1;
}

int q36_dn_l2(q36_tensor *y, q36_tensor *x, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, cd = (uint64_t)s->conv_dim;
    if (!rows || !s->k_heads || !q36_fits(x, rows * cd * F4) || !q36_fits(y, rows * cd * F4)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_L2);
        q36_bind(e, x, 0); q36_bind(e, y, 1);
        [e setBytes:&p length:sizeof(p) atIndex:2];
        q36_groups(e, rows * 2 * (uint64_t)s->k_heads, 1);
    }
    return 1;
}

/* Twin of q36_dn_chunk_args in metal/qwen36.metal. */
typedef struct { q36_state_args s; uint32_t first[8], n[8]; uint32_t chunk, capture; } q36_dn_chunk_args;

/* A segment of at most 8 rows of the prompt's DeltaNet chunks: the scan. */
static void q36_dn_short(q36_tensor *out, q36_tensor *state, q36_tensor *qk, q36_tensor *conv, q36_tensor *decay,
                         q36_tensor *beta, q36_tensor *snap, const q36_shape *s, int low, uint32_t first,
                         uint32_t n, int capture) {
    q36_state_args p = q36_state(s);
    p.rows = n;
    p.low = (uint32_t)low;
    p.snap = capture ? n - 1 : ~0u;
    id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_SCAN);
    uint64_t vector_skip = (uint64_t)first * s->conv_dim * F4, scalar_skip = (uint64_t)first * s->v_heads * F4;
    q36_bind_at(e, qk, vector_skip, 0); q36_bind_at(e, conv, vector_skip, 1);
    q36_bind_at(e, decay, scalar_skip, 2); q36_bind_at(e, beta, scalar_skip, 3);
    q36_bind(e, state, 4);
    q36_bind_at(e, out, (uint64_t)first * s->v_heads * 128 * F4, 5);
    [e setBytes:&p length:sizeof(p) atIndex:6];
    q36_bind(e, snap, 7);
    [e dispatchThreadgroups:MTLSizeMake(8, (NSUInteger)s->v_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

/* The prompt's DeltaNet in chunks of 32 rows (metal/qwen36.metal, q36_dn_chunk_*), cut at the
 * snapshot; segments of at most 8 rows run the scan. The state-independent parts of eight
 * chunks take three dispatches, then each chunk one. A state with its low plane is folded into
 * the high one first. The scratch holds eight prepared chunks: 10 MiB for 32 value heads. The
 * private scratch belongs to the one serial Metal backend, not to an expert cache. Encoded
 * commands retain an older buffer if this one grows. */
static int q36_dn_chunk(q36_tensor *out, q36_tensor *state, q36_tensor *qk, q36_tensor *conv,
                        q36_tensor *decay, q36_tensor *beta, q36_tensor *snap, const q36_shape *s, int low) {
    enum { SEGS = 96, STRIDE = 10304 };
    uint32_t first_of[SEGS], n_of[SEGS], capture_of[SEGS];
    int nseg = 0;
    for (uint32_t first = 0; first < (uint32_t)s->rows;) {
        uint32_t n = (uint32_t)s->rows - first;
        if (n > 32) n = 32;
        if (s->snap > 0 && (uint32_t)s->snap > first && (uint32_t)s->snap < first + n) n = (uint32_t)s->snap - first;
        if (nseg == SEGS) return 0;
        first_of[nseg] = first; n_of[nseg] = n;
        capture_of[nseg++] = s->snap > 0 && first + n == (uint32_t)s->snap;
        first += n;
    }
    const int kernels[5] = {K_DN_CHUNK_GRAM, K_DN_CHUNK_INV, K_DN_CHUNK_UW, K_DN_CHUNK_STEP, K_DN_FOLD};
    const NSUInteger shared[5] = {2112 * F4, 2048 * F4, 0, 1024 * F4, 0};
    for (int k = 0; k < 5; k++) {
        id<MTLComputePipelineState> pipe = g_pipe[kernels[k]];
        if (!pipe || pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 128 ||
            shared[k] + pipe.staticThreadgroupMemoryLength > g_device.maxThreadgroupMemoryLength) return 0;
    }
    uint64_t bytes = (uint64_t)8 * s->v_heads * STRIDE * F4;
    @autoreleasepool {
        if (!g_dn_chunk_scratch || g_dn_chunk_scratch.length < bytes) {
            id<MTLBuffer> next = [g_device newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModePrivate];
            if (!next) return 0;                /* nothing encoded: the caller runs the scan */
            g_dn_chunk_scratch = next;
        }
        if (low) {
            uint32_t cells = (uint32_t)(s->v_heads * 128 * 128);
            id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_FOLD);
            q36_bind(e, state, 0);
            [e setBytes:&cells length:sizeof(cells) atIndex:1];
            q36_threads(e, cells);
        }
        q36_dn_chunk_args a = {q36_state(s), {0}, {0}, 0, 0};
        a.s.low = (uint32_t)low;                /* the update keeps writing the low planes zero */
        for (int i = 0; i < nseg;) {
            if (n_of[i] <= 8) {
                q36_dn_short(out, state, qk, conv, decay, beta, snap, s, low, first_of[i], n_of[i], capture_of[i]);
                i++;
                continue;
            }
            /* the next eight chunks of at least 9 rows: prepared at once */
            int last = i, count = 0;
            for (int j = i; j < nseg && count < 8; j++)
                if (n_of[j] > 8) { a.first[count] = first_of[j]; a.n[count++] = n_of[j]; last = j; }
            id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_CHUNK_GRAM);
            q36_bind(e, qk, 0); q36_bind(e, decay, 1); q36_bind(e, beta, 2);
            [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:3];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            [e setThreadgroupMemoryLength:shared[0] atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)count, (NSUInteger)s->v_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            e = q36_encoder(K_DN_CHUNK_INV);
            [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:0];
            [e setBytes:&a length:sizeof(a) atIndex:1];
            [e setThreadgroupMemoryLength:shared[1] atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)count, (NSUInteger)s->v_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            e = q36_encoder(K_DN_CHUNK_UW);
            q36_bind(e, qk, 0); q36_bind(e, conv, 1); q36_bind(e, beta, 2);
            [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:3];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)count, (NSUInteger)s->v_heads, 2)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            for (int j = i, slot = 0; j <= last; j++) {
                if (n_of[j] <= 8) {             /* a short segment between them */
                    q36_dn_short(out, state, qk, conv, decay, beta, snap, s, low, first_of[j], n_of[j], capture_of[j]);
                    continue;
                }
                a.chunk = (uint32_t)slot++;
                a.capture = capture_of[j];
                e = q36_encoder(K_DN_CHUNK_STEP);
                q36_bind(e, qk, 0); q36_bind(e, state, 1); q36_bind(e, out, 2); q36_bind(e, snap, 3);
                [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:4];
                [e setBytes:&a length:sizeof(a) atIndex:5];
                [e setThreadgroupMemoryLength:shared[3] atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)s->v_heads, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            i = last + 1;
        }
    }
    return 1;
}

int q36_dn_high_only(const q36_shape *s) {
    return !g_exact && s->k_dim % 32 == 0 && s->k_dim <= 128 && s->v_dim % 4 == 0 && s->conv_dim % 4 == 0;
}

int q36_dn_delta(q36_tensor *out, q36_tensor *state, q36_tensor *qk, q36_tensor *conv,
                 q36_tensor *decay, q36_tensor *beta, q36_tensor *snap, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, vh = (uint64_t)s->v_heads, kd = (uint64_t)s->k_dim, vd = (uint64_t)s->v_dim;
    uint64_t cd = (uint64_t)s->conv_dim;
    if (!rows || !vh || !s->k_heads || vh % (uint64_t)s->k_heads || kd < 1 || kd > 128 || !vd ||
        !q36_fits(qk, rows * cd * F4) || !q36_fits(conv, rows * cd * F4) || !q36_fits(decay, rows * vh * F4) ||
        !q36_fits(beta, rows * vh * F4) || !q36_fits(state, vh * kd * vd * F4) ||
        !q36_fits(out, rows * vh * vd * F4) || s->snap < 0 || (uint64_t)s->snap > rows) return 0;
    /* The low plane of the state: the exact kernels need it; in fast mode the
     * state may have the high plane only, which the fast kernels keep. */
    int low = q36_fits(state, 2 * vh * kd * vd * F4);
    if (s->snap && !q36_fits(snap, (low ? 2 : 1) * vh * kd * vd * F4)) return 0;
    if (!s->snap) snap = state;                 /* bound, never written */
    /* fast mode: q36_dn_scan, not bit-identical; its float4 accesses need
     * 16-byte alignment */
    int fast = q36_dn_high_only(s) &&
               (qk->offset | conv->offset | state->offset | out->offset | snap->offset) % 16 == 0;
    /* Prompt batches in fast mode: chunks of 32 rows on the matrix units
     * (q36_dn_chunk). */
    if (!fast && !low) return 0;
    if (fast && rows > 8 && kd == 128 && vd == 128 && vh <= 64 &&
        q36_dn_chunk(out, state, qk, conv, decay, beta, snap, s, low)) return 1;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        p.low = (uint32_t)low;
        id<MTLComputeCommandEncoder> e = q36_encoder(fast ? K_DN_SCAN : rows == 1 ? K_DN_DELTA_ROW : K_DN_DELTA);
        q36_bind(e, qk, 0); q36_bind(e, conv, 1); q36_bind(e, decay, 2); q36_bind(e, beta, 3);
        q36_bind(e, state, 4); q36_bind(e, out, 5);
        [e setBytes:&p length:sizeof(p) atIndex:6];
        q36_bind(e, snap, 7);
        if (fast)
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(vd + 15) / 16, (NSUInteger)vh, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        else
            q36_groups(e, (vd + 31) / 32, vh);
    }
    return 1;
}

int q36_attn_split(q36_tensor *query, q36_tensor *gate, q36_tensor *key, q36_tensor *q, q36_tensor *k,
                   const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, qh = (uint64_t)s->q_heads, kv = (uint64_t)s->kv_heads;
    uint64_t hd = (uint64_t)s->head_dim, qd = (uint64_t)s->q_head_dim;
    if (!rows || !qh || !kv || kv > qh || !q36_fits(q, rows * qh * qd * F4) || !q36_fits(k, rows * kv * hd * F4) ||
        !q36_fits(query, rows * qh * hd * F4) || !q36_fits(gate, rows * qh * hd * F4) ||
        !q36_fits(key, rows * kv * hd * F4)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN_SPLIT);
        q36_bind(e, q, 0); q36_bind(e, query, 1); q36_bind(e, gate, 2); q36_bind(e, k, 3); q36_bind(e, key, 4);
        [e setBytes:&p length:sizeof(p) atIndex:5];
        q36_threads(e, rows * qh * hd);
    }
    return 1;
}

int q36_attn_rope(q36_tensor *x, q36_tensor *rot, int heads, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, half = (uint64_t)s->rotary / 2;
    if (!rows || heads < 1 || !half || s->rotary > s->head_dim ||
        !q36_fits(x, rows * (uint64_t)heads * (uint64_t)s->head_dim * F4) || !q36_fits(rot, rows * half * 2 * F4))
        return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        p.heads = (uint32_t)heads;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN_ROPE);
        q36_bind(e, x, 0); q36_bind(e, rot, 1);
        [e setBytes:&p length:sizeof(p) atIndex:2];
        q36_threads(e, rows * (uint64_t)heads * half);
    }
    return 1;
}

/* The KV cache holds floats, or halves where q36_kv_half: its bytes tell. */
static uint64_t q36_kv_bytes(const q36_tensor *kc, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->kv_heads * (uint64_t)s->cap * (uint64_t)s->head_dim;
    return q36_fits(kc, rows * F4) ? F4 : 2;
}

int q36_kv_half(const q36_shape *s) {
    return !g_exact && s->kv_heads > 0 && s->q_heads == 8 * s->kv_heads && s->head_dim % 64 == 0 &&
           s->head_dim <= 256 &&
           g_pipe[K_ATTN_GQA_QK_HALF].maxTotalThreadsPerThreadgroup >= 128 &&
           g_pipe[K_ATTN_GQA_SOFTMAX].maxTotalThreadsPerThreadgroup >= 256 &&
           g_pipe[K_ATTN_GQA_PV_HALF].maxTotalThreadsPerThreadgroup >= 128;
}

int q36_attn_kv(q36_tensor *kc, q36_tensor *vc, q36_tensor *k, q36_tensor *v, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, kv = (uint64_t)s->kv_heads, hd = (uint64_t)s->head_dim;
    uint64_t es = q36_kv_bytes(kc, s), cache = kv * (uint64_t)s->cap * hd * es;
    if (!rows || s->pos < 0 || (uint64_t)s->pos + rows > (uint64_t)s->cap || !q36_fits(k, rows * kv * hd * F4) ||
        !q36_fits(v, rows * kv * hd * F4) || !q36_fits(kc, cache) || !q36_fits(vc, cache)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(es == F4 ? K_ATTN_KV : K_ATTN_KV_HALF);
        q36_bind(e, k, 0); q36_bind(e, v, 1); q36_bind(e, kc, 2); q36_bind(e, vc, 3);
        [e setBytes:&p length:sizeof(p) atIndex:4];
        q36_threads(e, rows * kv * hd);
    }
    return 1;
}

int q36_attn(q36_tensor *out, q36_tensor *q, q36_tensor *kc, q36_tensor *vc, q36_tensor *scores, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, qh = (uint64_t)s->q_heads, kv = (uint64_t)s->kv_heads;
    uint64_t hd = (uint64_t)s->head_dim, es = kv ? q36_kv_bytes(kc, s) : F4, cache = kv * (uint64_t)s->cap * hd * es;
    if (!rows || !kv || qh % kv || hd < 1 || hd > 256 || (uint64_t)s->pos + rows > (uint64_t)s->cap ||
        !q36_fits(q, rows * qh * hd * F4) || !q36_fits(out, rows * qh * hd * F4) ||
        !q36_fits(kc, cache) || !q36_fits(vc, cache)) return 0;
    /* A half cache is read by the fast kernels only: every decode step takes
     * the GQA path and every batch of two rows or more the matrix path. */
    int half = es != F4;
    if (half && !q36_kv_half(s)) return 0;
    uint64_t chunk = rows < Q36_ATTN_CHUNK ? rows : Q36_ATTN_CHUNK;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        /* Decode GQA on matrix units. The first plane is live probabilities;
         * partial PV starts strictly after it, sized by the actual frontier.
         * A 257-token full cache needs more than two planes at hd=256. */
        uint64_t parts = ((uint64_t)s->pos + 256) / 256; /* Q36_GQA_PART */
        if (!g_exact && rows == 1 && qh / kv == 8 && hd % 64 == 0 && (s->pos >= 127 || half) && scores &&
            g_pipe[K_ATTN_GQA_QK].maxTotalThreadsPerThreadgroup >= 128 &&
            g_pipe[K_ATTN_GQA_SOFTMAX].maxTotalThreadsPerThreadgroup >= 256 &&
            g_pipe[K_ATTN_GQA_PV].maxTotalThreadsPerThreadgroup >= 128 &&
            q36_fits(scores, qh * ((uint64_t)s->cap + parts * hd) * F4)) {
            id<MTLComputeCommandEncoder> e = q36_encoder(half ? K_ATTN_GQA_QK_HALF : K_ATTN_GQA_QK);
            q36_bind(e, q, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e setThreadgroupMemoryLength:(64 + 8) * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->pos + 64) / 64, kv, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            e = q36_encoder(K_ATTN_GQA_SOFTMAX);
            q36_bind(e, scores, 0);
            [e setBytes:&p length:sizeof(p) atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(qh, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            e = q36_encoder(half ? K_ATTN_GQA_PV_HALF : K_ATTN_GQA_PV);
            q36_bind(e, scores, 0); q36_bind(e, vc, 1);
            [e setBytes:&p length:sizeof(p) atIndex:2];
            [e setThreadgroupMemoryLength:(64 + 8) * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)hd / 64, (NSUInteger)parts, kv)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            e = q36_encoder(K_ATTN_GQA_REDUCE);
            q36_bind(e, scores, 0); q36_bind(e, out, 1);
            [e setBytes:&p length:sizeof(p) atIndex:2];
            q36_threads(e, qh * hd);
            return 1;
        }
        /* the maxima of every 32 positions after the scores */
        uint64_t tail = chunk * qh * (uint64_t)s->cap * F4, tiles = ((uint64_t)s->cap + 31) / 32;
        if (!g_exact && (rows > 8 || (half && rows > 1)) && qh == 8 * kv && hd % 256 == 0 && scores &&
            q36_fits(scores, tail + chunk * qh * tiles * F4)) {
            /* eight query heads per KV head: the matrices of 32 query vectors
             * (q36_attn_qk8, q36_attn_pv8), not bit-identical */
            for (uint64_t r0 = 0; r0 < rows; r0 += Q36_ATTN_CHUNK) {
                q36_state_args c = p;
                c.rows = (uint32_t)(rows - r0 < Q36_ATTN_CHUNK ? rows - r0 : Q36_ATTN_CHUNK);
                c.pos = p.pos + (uint32_t)r0;
                uint64_t skip = r0 * qh * hd * F4, n = (uint64_t)c.pos + c.rows;
                id<MTLComputeCommandEncoder> e = q36_encoder(half ? K_ATTN_QK8_HALF : K_ATTN_QK8);
                q36_bind_at(e, q, skip, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                q36_bind_at(e, scores, tail, 4);
                [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 3) / 4, (NSUInteger)(n + 127) / 128, kv)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                e = q36_encoder(half ? K_ATTN_PV8_HALF : K_ATTN_PV8);
                q36_bind(e, scores, 0); q36_bind(e, vc, 1); q36_bind_at(e, out, skip, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                q36_bind_at(e, scores, tail, 4);
                [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 3) / 4, (NSUInteger)hd / 256, kv)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return 1;
        }
        if (!g_exact && (rows > 8 || (half && rows > 1)) && hd % 64 == 0 && scores &&
            q36_fits(scores, chunk * qh * (uint64_t)s->cap * F4)) {
            /* prompt rows, Q36_ATTN_CHUNK at a time: scores, softmax and values on
             * the matrix units (q36_attn_qk), not bit-identical */
            for (uint64_t r0 = 0; r0 < rows; r0 += Q36_ATTN_CHUNK) {
                q36_state_args c = p;
                c.rows = (uint32_t)(rows - r0 < Q36_ATTN_CHUNK ? rows - r0 : Q36_ATTN_CHUNK);
                c.pos = p.pos + (uint32_t)r0;
                uint64_t skip = r0 * qh * hd * F4, n = (uint64_t)c.pos + c.rows;
                id<MTLComputeCommandEncoder> e = q36_encoder(half ? K_ATTN_QK_HALF : K_ATTN_QK);
                q36_bind_at(e, q, skip, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                [e setThreadgroupMemoryLength:(32 + 16) * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 15) / 16, (NSUInteger)(n + 31) / 32, qh)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                e = q36_encoder(K_ATTN_SOFTMAX);
                q36_bind(e, scores, 0);
                [e setBytes:&c length:sizeof(c) atIndex:1];
                q36_groups(e, (uint64_t)c.rows * qh, 1);
                e = q36_encoder(half ? K_ATTN_PV_HALF : K_ATTN_PV);
                q36_bind(e, scores, 0); q36_bind(e, vc, 1); q36_bind_at(e, out, skip, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                [e setThreadgroupMemoryLength:(32 + 16) * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 15) / 16, (NSUInteger)hd / 32, qh)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return 1;
        }
        if (half) return 0;                     /* no exact kernel reads a half cache */
        /* decode: the same result from three parallel steps (q36_attn_scores); a small batch (a speculative
         * verify) runs them row after row, each row at its own position, so each row has a decode step's bits */
        if (rows <= 8 && scores && qh / kv <= 8 && q36_fits(scores, 3 * qh * (uint64_t)s->cap * F4)) {
            for (uint64_t r = 0; r < rows; r++) {
                q36_state_args pr = p;
                pr.rows = 1;
                pr.pos = p.pos + (uint32_t)r;
                uint64_t skip = r * qh * hd * F4;
                id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN_SCORES);
                q36_bind_at(e, q, skip, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
                [e setBytes:&pr length:sizeof(pr) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(pr.pos + 32) / 32, kv, 1)
                  threadsPerThreadgroup:MTLSizeMake(32 * (NSUInteger)(qh / kv), 1, 1)];
                e = q36_encoder(K_ATTN_WEIGHTS);
                q36_bind(e, scores, 0);
                [e setBytes:&pr length:sizeof(pr) atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(qh, 1, 1)                   /* Q36_ATTN_THREADS */
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                e = q36_encoder(K_ATTN_VALUES);
                q36_bind(e, scores, 0); q36_bind(e, vc, 1); q36_bind_at(e, out, skip, 2);
                [e setBytes:&pr length:sizeof(pr) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(hd + 31) / 32, (NSUInteger)(qh + 1) / 2, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            return 1;
        }
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN);
        q36_bind(e, q, 0); q36_bind(e, kc, 1); q36_bind(e, vc, 2); q36_bind(e, out, 3);
        [e setBytes:&p length:sizeof(p) atIndex:4];
        q36_groups(e, rows * qh, 1);
    }
    return 1;
}

int q36_router_dot(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    /* FAST uses the dense vector/matrix reductions for actual and lookahead
     * routing. Exact mode retains the ordered router arithmetic below. */
    if (!g_exact) return q36_dot_i8(y, x, q, sc, rows, in, out);
    if (rows < 1 || in < 1 || out < 1 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ROUTER_DOT);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q36_threads(e, (uint64_t)rows * out);
    }
    return 1;
}

int q36_router_dot2(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc,
                    q36_tensor *y2, q36_tensor *x2, q36_tensor *q2, q36_tensor *sc2, int in, int out) {
    if (!g_exact) return q36_dot_i8(y, x, q, sc, 1, in, out) && q36_dot_i8(y2, x2, q2, sc2, 1, in, out);
    if (in < 1 || out < 1 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)in * F4) || !q36_fits(y, (uint64_t)out * F4) || !q36_fits(q2, (uint64_t)out * in) ||
        !q36_fits(sc2, (uint64_t)out * F4) || !q36_fits(x2, (uint64_t)in * F4) || !q36_fits(y2, (uint64_t)out * F4))
        return 0;
    @autoreleasepool {
        q36_dense_args a = {0, 1, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ROUTER_DOT2);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q36_bind(e, q2, 5); q36_bind(e, sc2, 6); q36_bind(e, x2, 7); q36_bind(e, y2, 8);
        q36_threads(e, 2 * (uint64_t)out);
    }
    return 1;
}

int q36_shared_dot(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    if (!g_exact) return q36_dot_i8(y, x, q, sc, rows, in, out);
    return q36_router_dot(y, x, q, sc, rows, in, out);
}

int q36_router_softmax(q36_tensor *prob, q36_tensor *logits, q36_tensor *bias, int rows, int experts) {
    if (rows < 1 || experts < 1 || !q36_fits(logits, (uint64_t)rows * experts * F4) ||
        !q36_fits(prob, (uint64_t)rows * experts * F4) || !q36_fits(bias, (uint64_t)experts * F4)) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, 0, (uint32_t)experts, 0, 1, 0, 0};
        int row = rows <= Q36_ROW_ROWS && experts <= Q36_ROW_MAX;
        /* fast mode: a threadgroup per row and the sum in parallel, not in expert
         * order on one thread, for every batch size (the same bits in any batch) */
        int fast = !g_exact && g_pipe[K_ROUTER_SOFTMAX_FAST].maxTotalThreadsPerThreadgroup >= 256;
        id<MTLComputeCommandEncoder> e = q36_encoder(fast ? K_ROUTER_SOFTMAX_FAST : row ? K_ROUTER_SOFTMAX_ROW
                                                                                      : K_ROUTER_SOFTMAX);
        q36_bind(e, logits, 0); q36_bind(e, bias, 1); q36_bind(e, prob, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (fast || row) q36_rows(e, (uint64_t)rows); else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_router_select(q36_tensor *ids, q36_tensor *weights, q36_tensor *prob, int rows, int experts,
                      int topk, int groups, int topk_groups) {
    if (rows < 1 || experts < 1 || experts > 256 || topk < 1 || topk > 8 || topk > experts ||
        groups < 1 || experts % groups || !q36_fits(prob, (uint64_t)rows * experts * F4) ||
        !q36_fits(ids, (uint64_t)rows * topk * 4) || !q36_fits(weights, (uint64_t)rows * topk * F4)) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, 0, (uint32_t)experts, (uint32_t)topk, (uint32_t)groups,
                             (uint32_t)topk_groups, 0};
        int row = rows <= Q36_ROW_ROWS && groups == 1;
        id<MTLComputeCommandEncoder> e = q36_encoder(row ? K_ROUTER_SELECT_ROW : K_ROUTER_SELECT);
        q36_bind(e, prob, 0); q36_bind(e, ids, 1); q36_bind(e, weights, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (row) q36_rows(e, (uint64_t)rows); else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_silu_mul(q36_tensor *h, q36_tensor *g, q36_tensor *u, int n) {
    if (n < 1 || !q36_fits(g, n * F4) || !q36_fits(u, n * F4) || !q36_fits(h, n * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {(uint32_t)n, 0, 0, 0, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_SILU_MUL);
        q36_bind(e, u, 0); q36_bind(e, g, 1); q36_bind(e, h, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}

int q36_shared_gate(q36_tensor *gate, q36_tensor *x, q36_tensor *w, int rows, int hidden) {
    if (rows < 1 || hidden < 1 || !q36_fits(x, (uint64_t)rows * hidden * F4) ||
        !q36_fits(gate, (uint64_t)rows * F4) || (w && !q36_fits(w, (uint64_t)hidden * F4))) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, (uint32_t)hidden, 0, 0, 1, 0, w ? 1u : 0u};
        int row = rows <= Q36_ROW_ROWS && w && hidden <= Q36_ROW_MAX;
        id<MTLComputeCommandEncoder> e = q36_encoder(row ? K_SHARED_GATE_ROW : K_SHARED_GATE);
        q36_bind(e, x, 0); q36_bind(e, w ? w : x, 1); q36_bind(e, gate, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (row) q36_rows(e, (uint64_t)rows); else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_scale_rows(q36_tensor *x, q36_tensor *s, int rows, int hidden) {
    if (rows < 1 || hidden < 1 || !q36_fits(x, (uint64_t)rows * hidden * F4) || !q36_fits(s, (uint64_t)rows * F4))
        return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, (uint32_t)hidden, 0, 0, 1, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_SCALE_ROWS);
        q36_bind(e, x, 0); q36_bind(e, s, 1);
        [e setBytes:&a length:sizeof(a) atIndex:2];
        q36_threads(e, (uint64_t)rows * hidden);
    }
    return 1;
}

/* Bytes of one expert slot: three planar int4 matrices (3n/2 bytes), then,
 * from byte `scales`, their 3n/64 float scales. */
static uint64_t q36_slot_bytes(int hidden, int inter, size_t scales) {
    uint64_t n = (uint64_t)hidden * inter;
    if (scales < 3 * n / 2) return UINT64_MAX;
    return (uint64_t)scales + 3 * (n / 64) * F4;
}

/* Every pair names a bound slot and a choice inside the batch. The CPU wrote
 * the pairs, so reading them back here costs nothing. */
static int q36_pairs_ok(q36_tensor *pairs, int first, int n, q36_tensor *const slots[8], int rows, int topk,
                        uint64_t slot_bytes) {
    uint64_t choices = (uint64_t)rows * topk;
    if (first < 0 || n < 1 || choices > 0x10000000u || !q36_fits(pairs, ((uint64_t)first + n) * 4)) return 0;
    const uint32_t *p = (const uint32_t *)q36_tensor_data(pairs) + first;
    for (int i = 0; i < n; i++) {
        uint32_t slot = p[i] >> 28;
        if (slot > 7 || (p[i] & 0x0fffffffu) >= choices || !q36_fits(slots[slot], slot_bytes)) return 0;
    }
    return 1;
}

/* Where each slot's choices sit in pairs[first, first + n); the largest count,
 * or 0 when a slot's choices are not contiguous. */
static uint32_t q36_expert_ranges(q36_tensor *pairs, int first, int n, uint32_t off[8], uint32_t cnt[8]) {
    const uint32_t *pp = (const uint32_t *)q36_tensor_data(pairs) + first;
    uint32_t most = 0;
    memset(off, 0, 8 * sizeof(uint32_t));
    memset(cnt, 0, 8 * sizeof(uint32_t));
    for (int i = 0; i < n; i++) {
        uint32_t slot = pp[i] >> 28;
        if (slot > 7) return 0;
        if (!cnt[slot]) off[slot] = (uint32_t)i;
        else if (off[slot] + cnt[slot] != (uint32_t)i) return 0;
        if (++cnt[slot] > most) most = cnt[slot];
    }
    return most;
}

static int q36_experts(int kernel, q36_tensor *out, uint64_t out_bytes, q36_tensor *in, uint64_t in_bytes,
                       q36_tensor *pairs, int first, int n, q36_tensor *const slots[8], int rows, int hidden,
                       int inter, int topk, size_t scales, int width) {
    if (rows < 1 || topk < 1 || topk > 8 || hidden < 64 || inter < 64 || hidden % 64 || inter % 64 ||
        scales % 4 || !q36_fits(out, out_bytes) || !q36_fits(in, in_bytes) ||
        !q36_pairs_ok(pairs, first, n, slots, rows, topk, q36_slot_bytes(hidden, inter, scales))) return 0;
    @autoreleasepool {
        q36_expert_args a = {(uint32_t)hidden, (uint32_t)inter, (uint32_t)topk, (uint32_t)rows,
                             (uint32_t)first, (uint32_t)n, (uint64_t)scales};
        struct { uint32_t off[8], cnt[8]; } rg;
        uint32_t tile = 0;
        if (!g_exact && rows > 8 && (kernel == K_EXPERT_GATE_UP || kernel == K_EXPERT_DOWN))
            tile = q36_expert_ranges(pairs, first, n, rg.off, rg.cnt);
        if (tile > 0 && in->offset % 16 == 0 && out->offset % 8 == 0) {
            /* prompt batches on the matrix units (q36_expert_*_mm): up to 64
             * choices of a slot and 64 columns per threadgroup, the last one as
             * many row blocks of 8 as the slot has left */
            int gate_up = kernel == K_EXPERT_GATE_UP;
            NSUInteger cols = gate_up ? (NSUInteger)inter / 32 : (NSUInteger)hidden / 64;
            /* the last tile of each slot with 1 to 4 row blocks: q36_expert_*_mm4 */
            id<MTLComputeCommandEncoder> e = q36_encoder(gate_up ? K_EXPERT_GATE_UP_MM4 : K_EXPERT_DOWN_MM4);
            q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
            [e setBytes:&a length:sizeof(a) atIndex:3];
            for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
            [e setBytes:&rg length:sizeof(rg) atIndex:12];
            [e dispatchThreadgroups:MTLSizeMake(1, cols, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (tile <= 32) return 1;           /* no slot has a tile of 5 row blocks or more */
            /* bound again: QWEN36_KERNEL_PROFILE gives this dispatch an encoder of its own */
            e = q36_encoder(gate_up ? K_EXPERT_GATE_UP_MM : K_EXPERT_DOWN_MM);
            q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
            [e setBytes:&a length:sizeof(a) atIndex:3];
            for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
            [e setBytes:&rg length:sizeof(rg) atIndex:12];
            [e setThreadgroupMemoryLength:64 * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((tile + 63) / 64, cols, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
        NSUInteger most = g_pipe[kernel].maxTotalThreadsPerThreadgroup;
        [e dispatchThreads:MTLSizeMake((NSUInteger)width, (NSUInteger)n, 1)
            threadsPerThreadgroup:MTLSizeMake(most < 64 ? most : 64, 1, 1)];
    }
    return 1;
}

int q36_expert_gate_up(q36_tensor *h, q36_tensor *x, q36_tensor *pairs, int first, int n,
                       q36_tensor *const slots[8], int rows, int hidden, int inter, int topk, size_t scales) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts(K_EXPERT_GATE_UP, h, choices * inter * F4, x, (uint64_t)rows * hidden * F4, pairs, first, n,
                       slots, rows, hidden, inter, topk, scales, inter);
}

int q36_expert_down(q36_tensor *y, q36_tensor *h, q36_tensor *pairs, int first, int n,
                    q36_tensor *const slots[8], int rows, int hidden, int inter, int topk, size_t scales) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts(K_EXPERT_DOWN, y, choices * hidden * F4, h, choices * inter * F4, pairs, first, n,
                       slots, rows, hidden, inter, topk, scales, hidden);
}

int q36_expert_sum(q36_tensor *out, q36_tensor *y, q36_tensor *weights, q36_tensor *shared,
                   q36_tensor *residual, int rows, int hidden, int topk) {
    uint64_t cells = (uint64_t)rows * hidden;
    if (rows < 1 || hidden < 1 || topk < 1 || topk > 8 || cells > UINT32_MAX ||
        !q36_fits(out, cells * F4) || !q36_fits(y, cells * topk * F4) ||
        !q36_fits(weights, (uint64_t)rows * topk * F4) || !q36_fits(shared, cells * F4) ||
        !q36_fits(residual, cells * F4)) return 0;
    @autoreleasepool {
        q36_expert_args a = {(uint32_t)hidden, 0, (uint32_t)topk, (uint32_t)rows, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_EXPERT_SUM);
        q36_bind(e, y, 0); q36_bind(e, weights, 1); q36_bind(e, shared, 2);
        q36_bind(e, residual, 3); q36_bind(e, out, 4);
        [e setBytes:&a length:sizeof(a) atIndex:5];
        q36_threads(e, cells);
    }
    return 1;
}

/* ---- the slots by address (a decode step submitted ahead) ------------------ */

/* The kernels above are handed their eight slots when the batch is encoded, after the
 * CPU has read the router's choices. q36_expert_*_tab find a slot themselves, in a table
 * of GPU addresses (Metal 3), so a layer's experts can be encoded before its router has
 * run. A slot must come from the pool's heaps (q36_tensor_new_pooled): the heaps are
 * what is kept resident for the kernels, in a residency set on the queue (macOS 15),
 * since nothing binds a slot's buffer. */

int q36_slot_table_supported(void) {
    if (!g_device || g_pool_on == 0) return 0;
    if (@available(macOS 15.0, *)) return [g_device supportsFamily:MTLGPUFamilyMetal3];
    return 0;
}

/* entry `key` of a table of 8-byte entries and of its presence bytes: the slot's address, or cleared */
int q36_slot_table_set(q36_tensor *table, q36_tensor *present, size_t key, q36_tensor *slot) {
    if (!table || !present || (key + 1) * 8 > table->bytes || key >= present->bytes) return 0;
    uint64_t *t = (uint64_t *)q36_tensor_data(table);
    uint8_t *p = (uint8_t *)q36_tensor_data(present);
    if (!slot) { t[key] = 0; p[key] = 0; return 1; }
    if (@available(macOS 13.0, *)) {
        if (!slot->buffer.heap) return 0;       /* a buffer of its own: nothing keeps it resident for the kernels */
        t[key] = slot->buffer.gpuAddress + slot->offset;
        p[key] = 1;
        return 1;
    }
    return 0;
}

/* A pooled slot's address for the table, 0 for a slot that is not from the pool. */
uint64_t q36_slot_address(q36_tensor *slot) {
    if (@available(macOS 13.0, *))
        if (slot && slot->buffer.heap) return slot->buffer.gpuAddress + slot->offset;
    return 0;
}

/* After the table is filled: every heap of the pool resident for the queue's batches. */
int q36_slot_table_commit(void) {
    if (!q36_slot_table_supported()) return 0;
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            pthread_mutex_lock(&g_pool_lock);
            NSUInteger n = g_pool.count;
            int ok = 1;
            if (!g_slot_residency) {
                NSError *error = nil;
                MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
                d.label = @"qwen36 expert slots";
                d.initialCapacity = n;
                g_slot_residency = [g_device newResidencySetWithDescriptor:d error:&error];
                if (g_slot_residency) [g_queue addResidencySet:g_slot_residency];
                else ok = 0;
                g_slot_heaps = 0;
            }
            if (ok && n > g_slot_heaps) {
                id<MTLResidencySet> set = g_slot_residency;
                for (NSUInteger i = g_slot_heaps; i < n; i++) [set addAllocation:g_pool[i]];
                [set commit];
                [set requestResidency];
                g_slot_heaps = n;
            }
            pthread_mutex_unlock(&g_pool_lock);
            return ok;
        }
    }
    return 0;
}

/* The pool's heaps resident for the queue whether or not a table reads them
 * (QWEN36_SLOT_RESIDENCY, on unless 0). A step that waits binds its slots batch by batch,
 * and with nothing asking for them to stay, macOS made the heaps resident again for each
 * batch: under memory pressure 4 to 239 ms a decode step on a GGUF, against 1 ms with the set
 * (docs/experiments/qwen36-gguf-decode-ahead-2026-12-01). Returns 1 when the set holds
 * them. */
int q36_slot_residency(void) {
    const char *e = getenv("QWEN36_SLOT_RESIDENCY");
    if (e && *e == '0') return 0;
    return q36_slot_table_commit();
}

static int q36_experts_tab(int kernel, q36_tensor *out, uint64_t out_bytes, q36_tensor *in, uint64_t in_bytes,
                           q36_tensor *ids, q36_tensor *table, q36_tensor *present, q36_tensor *status,
                           int base, int experts, int rows, int hidden, int inter, int topk, size_t scales, int width) {
    uint64_t choices = (uint64_t)rows * topk;
    if (rows < 1 || topk < 1 || topk > 8 || hidden < 64 || inter < 64 || hidden % 64 || inter % 64 || scales % 4 ||
        base < 0 || experts < 1 || !g_slot_residency || !q36_fits(out, out_bytes) || !q36_fits(in, in_bytes) ||
        !q36_fits(ids, choices * 4) || !q36_fits(table, ((uint64_t)base + experts) * 8) ||
        !q36_fits(present, (uint64_t)base + experts) || !q36_fits(status, 8)) return 0;
    @autoreleasepool {
        q36_expert_tab_args a = {(uint32_t)hidden, (uint32_t)inter, (uint32_t)topk, (uint32_t)rows,
                                 (uint32_t)base, (uint32_t)experts, (uint64_t)scales};
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, in, 0); q36_bind(e, ids, 1); q36_bind(e, out, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_bind(e, table, 4); q36_bind(e, present, 5); q36_bind(e, status, 6);
        NSUInteger most = g_pipe[kernel].maxTotalThreadsPerThreadgroup;
        [e dispatchThreads:MTLSizeMake((NSUInteger)width, (NSUInteger)choices, 1)
            threadsPerThreadgroup:MTLSizeMake(most < 64 ? most : 64, 1, 1)];
    }
    return 1;
}

int q36_expert_gate_up_tab(q36_tensor *h, q36_tensor *x, q36_tensor *ids, q36_tensor *table, q36_tensor *present,
                           q36_tensor *status, int base, int experts, int rows, int hidden, int inter, int topk,
                           size_t scales) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_tab(K_EXPERT_GATE_UP_TAB, h, choices * inter * F4, x, (uint64_t)rows * hidden * F4, ids, table,
                           present, status, base, experts, rows, hidden, inter, topk, scales, inter);
}

int q36_expert_down_tab(q36_tensor *y, q36_tensor *h, q36_tensor *ids, q36_tensor *table, q36_tensor *present,
                        q36_tensor *status, int base, int experts, int rows, int hidden, int inter, int topk,
                        size_t scales) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_tab(K_EXPERT_DOWN_TAB, y, choices * hidden * F4, h, choices * inter * F4, ids, table,
                           present, status, base, experts, rows, hidden, inter, topk, scales, hidden);
}

/* ---- GGUF matrices --------------------------------------------------------- */

uint64_t q36_gq_row_bytes(int type, int n) {
    int block, bytes;
    switch (type) {             /* ggml_quants.h's GQ_TYPES */
    case 8:  block = 32;  bytes = 34;  break;    /* Q8_0 */
    case 12: block = 256; bytes = 144; break;    /* Q4_K */
    case 13: block = 256; bytes = 176; break;    /* Q5_K */
    case 14: block = 256; bytes = 210; break;    /* Q6_K */
    case 20: block = 32;  bytes = 18;  break;    /* IQ4_NL */
    case 23: block = 256; bytes = 136; break;    /* IQ4_XS */
    default: return 0;
    }
    return n > 0 && n % block == 0 ? (uint64_t)(n / block) * bytes : 0;
}

/* Fast mode's matrix-vector kernels (q36_gqf_part): the lanes a row of the type and n inputs takes, a power of two from
 * the type's lanes a block (4 a Q8_0 block, 8 a Q4_K or Q5_K block, 16 a Q6_K block, 1 a step of the others) up to
 * the row's, at most 32. */
static uint32_t q36_gq_lanes(int type, int n) {
    uint32_t lpb = type == 8 ? 4 : type == 12 || type == 13 ? 8 : type == 14 ? 16 : 1, lpr = lpb;
    uint32_t units = lpb * (uint32_t)n / (type == 8 || lpb == 1 ? 32 : 256);
    while (lpr < 32 && lpr < units) lpr *= 2;
    return lpr;
}

/* The checks of a product of `rows` rows of x by a GGUF matrix of out rows; its row bytes, 0 when refused.
 * The blocks' f16 fields are read as halves: the weights must start at an even offset. */
static uint64_t q36_gq_fits(q36_tensor *y, q36_tensor *x, q36_tensor *w, int type, int rows, int in, int out) {
    uint64_t rb = q36_gq_row_bytes(type, in);
    if (rows < 1 || out < 1 || !rb || rb > UINT32_MAX || (uint64_t)rows * out > UINT32_MAX ||
        !q36_fits(w, rb * (uint64_t)out) || w->offset % 2 || !q36_fits(x, (uint64_t)rows * in * F4) ||
        !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    return rb;
}

int q36_gq_dequant(q36_tensor *y, q36_tensor *w, int type, int rows, int in) {
    uint64_t rb = q36_gq_row_bytes(type, in);
    if (rows < 1 || !rb || rb > UINT32_MAX || (uint64_t)rows * (in / 32) > UINT32_MAX ||
        !q36_fits(w, rb * (uint64_t)rows) || w->offset % 2 || !q36_fits(y, (uint64_t)rows * in * F4)) return 0;
    @autoreleasepool {
        q36_gq_args a = {(uint32_t)rows, (uint32_t)in, 0, (uint32_t)type, (uint32_t)rb, 1.f, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_GQ_DEQUANT);
        q36_bind(e, w, 0); [e setBuffer:g_gq_table offset:0 atIndex:1]; q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)rows * (in / 32));
    }
    return 1;
}

int q36_dot_gq(q36_tensor *y, q36_tensor *x, q36_tensor *w, int type, float scale, int rows, int in, int out) {
    uint64_t rb = q36_gq_fits(y, x, w, type, rows, in, out);
    if (!rb) return 0;
    @autoreleasepool {
        q36_gq_args a = {(uint32_t)rows, (uint32_t)in, (uint32_t)out, (uint32_t)type, (uint32_t)rb, scale,
                         q36_gq_lanes(type, in)};
        /* fast mode: decode and verifies on q36_gq_lanes lanes a row (the one-row 32-lane kernel where it fits),
         * prompt batches on the matrix units */
        int k = g_exact ? K_DOT_GQ_EXACT : rows == 1 && a.lpr == 32 ? K_DOT_GQ_ROW32 : rows <= 8 ? K_DOT_GQ_VEC
                : g_pipe[K_DOT_GQ_MM].maxTotalThreadsPerThreadgroup >= 128 ? K_DOT_GQ_MM : K_DOT_GQ_EXACT;
        id<MTLComputeCommandEncoder> e = q36_encoder(k);
        if (!e) return 0;
        q36_bind(e, w, 0); [e setBuffer:g_gq_table offset:0 atIndex:1]; q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        if (k == K_DOT_GQ_MM) {
            [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];      /* the x tile */
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (k == K_DOT_GQ_VEC || k == K_DOT_GQ_ROW32) {
            q36_groups(e, ((uint64_t)out + 32 / a.lpr - 1) / (32 / a.lpr), 1);
        } else {
            q36_threads(e, (uint64_t)rows * out);
        }
    }
    return 1;
}

int q36_dot_f32(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int in, int out) {
    if (rows < 1 || in < 1 || out < 1 || (uint64_t)rows * out > UINT32_MAX || !q36_fits(w, (uint64_t)out * in * F4) ||
        w->offset % 4 || !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_gq_args a = {(uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 1.f, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_F32);
        q36_bind(e, w, 0); q36_bind(e, x, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_groups(e, (uint64_t)rows * out, 1);
    }
    return 1;
}

static int q36_experts_gq(int kernel, q36_tensor *out, uint64_t out_bytes, q36_tensor *in, uint64_t in_bytes,
                          q36_tensor *pairs, int first, int n, q36_tensor *const slots[8], int rows, int hidden,
                          int inter, int topk, const q36_gq_experts *t, int width) {
    uint64_t rbg = t ? q36_gq_row_bytes(t->gate, hidden) : 0, rbu = t ? q36_gq_row_bytes(t->up, hidden) : 0;
    uint64_t rbd = t ? q36_gq_row_bytes(t->down, inter) : 0;
    if (rows < 1 || topk < 1 || topk > 8 || !rbg || !rbu || !rbd || rbg > UINT32_MAX || rbu > UINT32_MAX ||
        rbd > UINT32_MAX || !q36_fits(out, out_bytes) || !q36_fits(in, in_bytes) ||
        !q36_pairs_ok(pairs, first, n, slots, rows, topk, (rbg + rbu) * inter + rbd * hidden)) return 0;
    for (int k = 0; k < 8; k++)
        if (slots[k] && slots[k]->offset % 2) return 0;   /* the blocks' f16 fields are read as halves */
    @autoreleasepool {
        /* fast mode: the lanes a row of q36_gqf_part (gate and up share a row's lanes) */
        int gate_up = kernel == K_EXPERT_GATE_UP_GQ;
        uint32_t lpr = gate_up ? q36_gq_lanes(t->gate, hidden) : q36_gq_lanes(t->down, inter);
        if (gate_up && q36_gq_lanes(t->up, hidden) > lpr) lpr = q36_gq_lanes(t->up, hidden);
        q36_expert_gq_args a = {(uint32_t)hidden, (uint32_t)inter, (uint32_t)topk, (uint32_t)rows, (uint32_t)first,
                                (uint32_t)n, (uint32_t)t->gate, (uint32_t)t->up, (uint32_t)t->down, (uint32_t)rbg,
                                (uint32_t)rbu, (uint32_t)rbd, rbg * inter, (rbg + rbu) * inter, {0}, {0}, {0}, lpr};
        memcpy(a.sg, t->sg, sizeof a.sg);
        memcpy(a.su, t->su, sizeof a.su);
        memcpy(a.sd, t->sd, sizeof a.sd);
        struct { uint32_t off[8], cnt[8]; } rg;
        uint32_t tile = !g_exact && rows > 8 ? q36_expert_ranges(pairs, first, n, rg.off, rg.cnt) : 0;
        int mm = gate_up ? K_EXPERT_GATE_UP_GQ_MM : K_EXPERT_DOWN_GQ_MM;
        int mm4 = gate_up ? K_EXPERT_GATE_UP_GQ_MM4 : K_EXPERT_DOWN_GQ_MM4;
        if (tile > 0 && g_pipe[mm].maxTotalThreadsPerThreadgroup >= 128 &&
            g_pipe[mm4].maxTotalThreadsPerThreadgroup >= 128) {
            /* fast prompt batches on the matrix units, as q36_experts': up to 64 choices of a slot and 64 columns
             * a threadgroup (gate_up: 32 outputs, gate and up both), the last tile of each slot with 1 to 4 row
             * blocks of 8 in q36_expert_*_gq_mm4 */
            NSUInteger cols = gate_up ? ((NSUInteger)inter + 31) / 32 : ((NSUInteger)hidden + 63) / 64;
            id<MTLComputeCommandEncoder> e = q36_encoder(mm4);
            q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
            [e setBytes:&a length:sizeof(a) atIndex:3];
            for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
            [e setBuffer:g_gq_table offset:0 atIndex:12];
            [e setBytes:&rg length:sizeof(rg) atIndex:13];
            [e dispatchThreadgroups:MTLSizeMake(1, cols, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (tile <= 32) return 1;           /* no slot has a tile of 5 row blocks or more */
            e = q36_encoder(mm);
            [e setThreadgroupMemoryLength:64 * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((tile + 63) / 64, cols, 8)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if (!g_exact)
            kernel = gate_up ? (lpr == 32 ? K_EXPERT_GATE_UP_GQ_VEC32 : K_EXPERT_GATE_UP_GQ_VEC)
                     : lpr == 32 ? K_EXPERT_DOWN_GQ_VEC32 : lpr == 16 ? K_EXPERT_DOWN_GQ_VEC16 : K_EXPERT_DOWN_GQ_VEC;
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
        [e setBuffer:g_gq_table offset:0 atIndex:12];
        if (!g_exact) {
            q36_groups(e, ((uint64_t)width + 32 / lpr - 1) / (32 / lpr), (uint64_t)n);
        } else {
            NSUInteger most = g_pipe[kernel].maxTotalThreadsPerThreadgroup;
            [e dispatchThreads:MTLSizeMake((NSUInteger)width, (NSUInteger)n, 1)
                threadsPerThreadgroup:MTLSizeMake(most < 64 ? most : 64, 1, 1)];
        }
    }
    return 1;
}

/* A GGUF's experts by the table (q36_expert_*_gq_tab): the router's choices in ids, in the kernel of
 * the mode that q36_experts_gq takes for a decode step (rows <= 8), so each choice gets the bits it
 * gets alone there. factors: 3 floats a key (gate, up, down). */
static int q36_experts_gq_tab(int gate_up, q36_tensor *out, uint64_t out_bytes, q36_tensor *in, uint64_t in_bytes,
                              q36_tensor *ids, q36_tensor *table, q36_tensor *present, q36_tensor *status,
                              q36_tensor *factors, int base, int experts, int rows, int hidden, int inter, int topk,
                              const q36_gq_experts *t, int width) {
    uint64_t choices = (uint64_t)rows * topk;
    uint64_t rbg = t ? q36_gq_row_bytes(t->gate, hidden) : 0, rbu = t ? q36_gq_row_bytes(t->up, hidden) : 0;
    uint64_t rbd = t ? q36_gq_row_bytes(t->down, inter) : 0;
    if (rows < 1 || rows > 8 || topk < 1 || topk > 8 || !rbg || !rbu || !rbd || rbg > UINT32_MAX ||
        rbu > UINT32_MAX || rbd > UINT32_MAX || base < 0 || experts < 1 || !g_slot_residency ||
        !q36_fits(out, out_bytes) || !q36_fits(in, in_bytes) || !q36_fits(ids, choices * 4) ||
        !q36_fits(table, ((uint64_t)base + experts) * 8) || !q36_fits(present, (uint64_t)base + experts) ||
        !q36_fits(status, 8) || !q36_fits(factors, ((uint64_t)base + experts) * 3 * F4)) return 0;
    @autoreleasepool {
        uint32_t lpr = gate_up ? q36_gq_lanes(t->gate, hidden) : q36_gq_lanes(t->down, inter);
        if (gate_up && q36_gq_lanes(t->up, hidden) > lpr) lpr = q36_gq_lanes(t->up, hidden);
        q36_expert_gq_args a = {(uint32_t)hidden, (uint32_t)inter, (uint32_t)topk, (uint32_t)rows, 0,
                                (uint32_t)choices, (uint32_t)t->gate, (uint32_t)t->up, (uint32_t)t->down,
                                (uint32_t)rbg, (uint32_t)rbu, (uint32_t)rbd, rbg * inter, (rbg + rbu) * inter,
                                {0}, {0}, {0}, lpr};
        struct { uint32_t base, experts; } at = {(uint32_t)base, (uint32_t)experts};
        int kernel = g_exact ? (gate_up ? K_EXPERT_GATE_UP_GQ_TAB : K_EXPERT_DOWN_GQ_TAB)
                     : gate_up ? (lpr == 32 ? K_EXPERT_GATE_UP_GQ_VEC32_TAB : K_EXPERT_GATE_UP_GQ_VEC_TAB)
                     : lpr == 32 ? K_EXPERT_DOWN_GQ_VEC32_TAB : lpr == 16 ? K_EXPERT_DOWN_GQ_VEC16_TAB
                                                           : K_EXPERT_DOWN_GQ_VEC_TAB;
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, in, 0); q36_bind(e, ids, 1); q36_bind(e, out, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_bind(e, table, 4); q36_bind(e, present, 5); q36_bind(e, status, 6); q36_bind(e, factors, 7);
        [e setBuffer:g_gq_table offset:0 atIndex:8];
        [e setBytes:&at length:sizeof(at) atIndex:9];
        if (!g_exact) {
            q36_groups(e, ((uint64_t)width + 32 / lpr - 1) / (32 / lpr), choices);
        } else {
            NSUInteger most = g_pipe[kernel].maxTotalThreadsPerThreadgroup;
            [e dispatchThreads:MTLSizeMake((NSUInteger)width, (NSUInteger)choices, 1)
                threadsPerThreadgroup:MTLSizeMake(most < 64 ? most : 64, 1, 1)];
        }
    }
    return 1;
}

int q36_expert_gate_up_gq_tab(q36_tensor *h, q36_tensor *x, q36_tensor *ids, q36_tensor *table, q36_tensor *present,
                              q36_tensor *status, q36_tensor *factors, int base, int experts, int rows, int hidden,
                              int inter, int topk, const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq_tab(1, h, choices * inter * F4, x, (uint64_t)rows * hidden * F4, ids, table, present,
                              status, factors, base, experts, rows, hidden, inter, topk, t, inter);
}

int q36_expert_down_gq_tab(q36_tensor *y, q36_tensor *h, q36_tensor *ids, q36_tensor *table, q36_tensor *present,
                           q36_tensor *status, q36_tensor *factors, int base, int experts, int rows, int hidden,
                           int inter, int topk, const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq_tab(0, y, choices * hidden * F4, h, choices * inter * F4, ids, table, present, status,
                              factors, base, experts, rows, hidden, inter, topk, t, hidden);
}

int q36_expert_gate_up_gq(q36_tensor *h, q36_tensor *x, q36_tensor *pairs, int first, int n,
                          q36_tensor *const slots[8], int rows, int hidden, int inter, int topk,
                          const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq(K_EXPERT_GATE_UP_GQ, h, choices * inter * F4, x, (uint64_t)rows * hidden * F4, pairs, first,
                          n, slots, rows, hidden, inter, topk, t, inter);
}

int q36_expert_down_gq(q36_tensor *y, q36_tensor *h, q36_tensor *pairs, int first, int n,
                       q36_tensor *const slots[8], int rows, int hidden, int inter, int topk,
                       const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq(K_EXPERT_DOWN_GQ, y, choices * hidden * F4, h, choices * inter * F4, pairs, first, n,
                          slots, rows, hidden, inter, topk, t, hidden);
}

/* ---- qwen38's decode step (qwen38_metal.h) ------------------------------------------------
 * The q38_ kernels of metal/qwen36.metal. One argument struct for all of them (q38_args). */
typedef struct {
    uint32_t n, rows, in, out, heads, kv, dim, rhalf, pos, cap, k0, k1, k2, k3, mode, flags;
    float eps, c0, c1, c2;
} q38_args;

static void q38_tg(id<MTLComputeCommandEncoder> e, uint64_t groups, uint64_t threads) {
    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

int q38k_rmsnorm(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int n, int x_stride, int y_stride,
                 int w_stride, int w_rows, int plain, float eps) {
    int wr = w_rows > 0 && w_rows < rows ? w_rows : rows;
    if (rows < 1 || n < 1 || x_stride < n || y_stride < n || w_stride < 0 || w_rows < 0 ||
        !q36_fits(x, ((uint64_t)(rows - 1) * x_stride + n) * F4) ||
        !q36_fits(y, ((uint64_t)(rows - 1) * y_stride + n) * F4) ||
        !q36_fits(w, ((uint64_t)(wr - 1) * w_stride + n) * F4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)n; a.rows = (uint32_t)rows; a.in = (uint32_t)x_stride; a.out = (uint32_t)y_stride;
        a.k0 = (uint32_t)w_stride; a.k1 = (uint32_t)w_rows; a.mode = plain ? 1u : 0u; a.eps = eps;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_RMSNORM);
        q36_bind(e, x, 0); q36_bind(e, w, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q38_tg(e, (uint64_t)rows, 256);
    }
    return 1;
}

int q38k_ew(q36_tensor *y, q36_tensor *x, q36_tensor *z, int n, int mode, float c) {
    if (n < 1 || mode < 0 || mode > 2 || !q36_fits(x, n * F4) || !q36_fits(y, n * F4) ||
        (mode == 2 && !q36_fits(z, n * F4))) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)n; a.mode = (uint32_t)mode; a.c0 = c;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_EW);
        q36_bind(e, x, 0); q36_bind(e, mode == 2 ? z : x, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}

int q38k_hc_mix(q36_tensor *mixed, q36_tensor *mix, q36_tensor *norm, int rows, int streams, int hidden) {
    uint64_t W = (uint64_t)streams * hidden;
    if (rows < 1 || streams < 1 || hidden < 1 || !q36_fits(mix, rows * W * F4) || !q36_fits(norm, rows * W * F4) ||
        !q36_fits(mixed, (uint64_t)rows * hidden * F4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)hidden; a.k0 = (uint32_t)streams; a.rows = (uint32_t)rows;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_HC_MIX);
        q36_bind(e, mix, 0); q36_bind(e, norm, 1); q36_bind(e, mixed, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)rows * hidden);
    }
    return 1;
}

int q38k_hc_apply_moe(q36_tensor *hyper, q36_tensor *inject, q36_tensor *y, q36_tensor *weights, int topk,
                      q36_tensor *shared, q36_tensor *gate, int rows, int streams, int hidden) {
    uint64_t W = (uint64_t)streams * hidden, R = (uint64_t)rows;
    int combine = shared != NULL, routed = weights != NULL;
    if (rows < 1 || streams < 1 || hidden < 1 || !q36_fits(hyper, R * W * F4) || !q36_fits(inject, R * streams * F4) ||
        (routed && (topk < 1 || !q36_fits(y, R * topk * hidden * F4) || !q36_fits(weights, R * topk * F4))) ||
        (!routed && !q36_fits(y, R * hidden * F4)) ||
        (combine && (!q36_fits(shared, R * hidden * F4) || !q36_fits(gate, R * F4))))
        return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)hidden; a.k0 = (uint32_t)streams; a.k1 = routed ? (uint32_t)topk : 0u; a.rows = (uint32_t)rows;
        a.mode = (combine ? 1u : 0u) | (routed ? 2u : 0u);
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_HC_APPLY);
        q36_bind(e, hyper, 0); q36_bind(e, inject, 1); q36_bind(e, y, 2);
        q36_bind(e, combine ? shared : y, 3); q36_bind(e, combine ? gate : y, 4);
        [e setBytes:&a length:sizeof(a) atIndex:5];
        q36_bind(e, routed ? weights : y, 6);
        q36_threads(e, R * W);
    }
    return 1;
}

int q38k_hc_apply(q36_tensor *hyper, q36_tensor *inject, q36_tensor *block, q36_tensor *shared, q36_tensor *gate,
                  int rows, int streams, int hidden) {
    return q38k_hc_apply_moe(hyper, inject, block, NULL, 0, shared, gate, rows, streams, hidden);
}

int q38k_dot_f32(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int in, int out) {
    if (!g_exact) return q36_dot_f32(y, x, w, rows, in, out);
    if (rows < 1 || in < 1 || out < 1 || !q36_fits(w, (uint64_t)out * in * F4) || w->offset % 4 || x->offset % 4 ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.in = (uint32_t)in; a.out = (uint32_t)out; a.rows = (uint32_t)rows;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_DOT_F32_SEQ);
        q36_bind(e, w, 0); q36_bind(e, x, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)rows * out);
    }
    return 1;
}

int q38k_attn_prep(q36_tensor *qo, q36_tensor *kc, q36_tensor *vc, q36_tensor *q, q36_tensor *k, q36_tensor *v,
                   q36_tensor *qn, q36_tensor *kn, q36_tensor *rot, int rows, int heads, int kv, int dim, int half,
                   int pos, int cap, int kv16, float eps) {
    uint64_t D = (uint64_t)dim, R = (uint64_t)rows;
    if (rows < 1 || heads < 1 || kv < 1 || dim < 1 || dim > 512 || half < 0 || 2 * half > dim || pos < 0 ||
        (uint64_t)pos + R > (uint64_t)cap ||
        !q36_fits(q, R * heads * 2 * D * F4) || !q36_fits(k, R * kv * D * F4) || !q36_fits(v, R * kv * D * F4) ||
        !q36_fits(qn, D * F4) || !q36_fits(kn, D * F4) || (half && !q36_fits(rot, R * 2 * (uint64_t)half * F4)) ||
        !q36_fits(qo, R * heads * D * F4) || !q36_fits(kc, kv * (uint64_t)cap * D * F4) ||
        !q36_fits(vc, kv * (uint64_t)cap * D * F4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.heads = (uint32_t)heads; a.kv = (uint32_t)kv; a.dim = (uint32_t)dim; a.rhalf = (uint32_t)half;
        a.pos = (uint32_t)pos; a.cap = (uint32_t)cap; a.flags = kv16 ? 1u : 0u; a.eps = eps; a.rows = (uint32_t)rows;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_ATTN_PREP);
        q36_bind(e, q, 0); q36_bind(e, k, 1); q36_bind(e, v, 2); q36_bind(e, qn, 3); q36_bind(e, kn, 4);
        q36_bind(e, half ? rot : qn, 5); q36_bind(e, qo, 6); q36_bind(e, kc, 7); q36_bind(e, vc, 8);
        [e setBytes:&a length:sizeof(a) atIndex:9];
        q38_tg(e, R * (uint64_t)(heads + kv), 256);
    }
    return 1;
}

/* The rows a row at position pos attends to (q38_attn_rows in metal/qwen36.metal). */
static uint64_t q38_attn_n(uint64_t pos, int ratio, int take) {
    uint64_t visible = pos + 1, blocks = visible / (uint64_t)ratio;
    return blocks > (uint64_t)take ? (uint64_t)take * ratio + visible - blocks * ratio : visible;
}

int q38k_attn(q36_tensor *out, q36_tensor *qo, q36_tensor *q, q36_tensor *kc, q36_tensor *vc, q36_tensor *sel,
              q36_tensor *scores, q36_tensor *part, int row0, int rows, int heads, int kv, int dim, int pos, int cap,
              int ratio, int take, int sel_stride, int chunk) {
    uint64_t D = (uint64_t)dim, QH = (uint64_t)heads, R = (uint64_t)rows, n_max = 0, end = (uint64_t)row0 + R;
    if (rows < 1 || row0 < 0 || pos < 0 || ratio < 1 || take < 1 || chunk < 1 || chunk > 64 || sel_stride < 0)
        return 0;
    for (uint64_t r = 0; r < R; r++) {
        uint64_t n = q38_attn_n((uint64_t)pos + r, ratio, take);
        if (n > n_max) n_max = n;
        if (n < (uint64_t)pos + r + 1 && n > (uint64_t)sel_stride) return 0;   /* a listed row: its list fits */
    }
    uint64_t chunks = (n_max + chunk - 1) / chunk;
    if (heads < 1 || kv < 1 || heads % kv || heads / kv > 16 || dim < 1 || n_max > Q38_ATTN_ROWS ||
        (uint64_t)pos + R > (uint64_t)cap ||
        !q36_fits(qo, end * QH * D * F4) || !q36_fits(q, end * QH * 2 * D * F4) ||
        !q36_fits(kc, kv * (uint64_t)cap * D * F4) || !q36_fits(vc, kv * (uint64_t)cap * D * F4) ||
        !q36_fits(out, end * QH * D * F4) || !q36_fits(sel, R * (uint64_t)(sel_stride ? sel_stride : 1) * 4) ||
        !q36_fits(scores, R * QH * Q38_ATTN_ROWS * F4) || !q36_fits(part, R * chunks * QH * D * F4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.heads = (uint32_t)heads; a.kv = (uint32_t)kv; a.dim = (uint32_t)dim; a.cap = (uint32_t)cap;
        a.pos = (uint32_t)pos; a.rows = (uint32_t)rows; a.in = (uint32_t)ratio; a.out = (uint32_t)take;
        a.mode = (uint32_t)sel_stride; a.k0 = Q38_ATTN_ROWS; a.k1 = (uint32_t)chunk; a.k2 = (uint32_t)chunks;
        uint64_t qo_at = (uint64_t)row0 * QH * D * F4, q_at = (uint64_t)row0 * QH * 2 * D * F4;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_ATTN_SCORES);
        q36_bind_at(e, qo, qo_at, 0); q36_bind(e, kc, 1); q36_bind(e, sel, 2); q36_bind(e, scores, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((n_max * QH + 255) / 256, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        e = q36_encoder(K_Q38_ATTN_SOFTMAX);
        q36_bind(e, scores, 0);
        [e setBytes:&a length:sizeof(a) atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(QH, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        e = q36_encoder(K_Q38_ATTN_VALUES);
        q36_bind(e, scores, 0); q36_bind(e, vc, 1); q36_bind(e, sel, 2); q36_bind(e, part, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((uint64_t)kv * chunks, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        e = q36_encoder(K_Q38_ATTN_COMBINE);
        q36_bind(e, part, 0); q36_bind_at(e, q, q_at, 1); q36_bind_at(e, out, qo_at, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((QH * D + 255) / 256, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return 1;
}

int q38k_idx_prep(q36_tensor *iq, q36_tensor *ik, q36_tensor *ip, q36_tensor *w, q36_tensor *rot, int rows, int heads,
                  int dim, int half, int pos, int cap, float eps) {
    uint64_t D = (uint64_t)dim, R = (uint64_t)rows;
    if (rows < 1 || heads < 1 || dim < 1 || dim > 512 || half < 0 || 2 * half > dim || pos < 0 ||
        (uint64_t)pos + R > (uint64_t)cap ||
        !q36_fits(ip, R * (heads + 1) * D * F4) || !q36_fits(w, D * F4) ||
        (half && !q36_fits(rot, R * 2 * (uint64_t)half * F4)) ||
        !q36_fits(iq, R * heads * D * F4) || !q36_fits(ik, (uint64_t)cap * D * F4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.dim = (uint32_t)dim; a.rhalf = (uint32_t)half; a.pos = (uint32_t)pos; a.k0 = (uint32_t)heads;
        a.k1 = 0; a.eps = eps; a.rows = (uint32_t)rows;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_IDX_PREP);
        q36_bind(e, ip, 0); q36_bind(e, w, 1); q36_bind(e, half ? rot : w, 2); q36_bind(e, iq, 3); q36_bind(e, ik, 4);
        [e setBytes:&a length:sizeof(a) atIndex:5];
        q38_tg(e, R * ((uint64_t)heads + 1), 256);
    }
    return 1;
}

int q38k_qsa_pool(q36_tensor *pk, q36_tensor *ik, q36_tensor *w, q36_tensor *rot, int dim, int half, int ratio,
                  int first, int blocks, float eps) {
    uint64_t D = (uint64_t)dim, end = (uint64_t)first + (uint64_t)blocks;
    if (dim < 1 || dim > 512 || half < 0 || 2 * half > dim || ratio < 1 || first < 0 || blocks < 1 ||
        !q36_fits(ik, end * ratio * D * F4) || !q36_fits(w, D * F4) ||
        (half && !q36_fits(rot, end * 2 * (uint64_t)half * F4)) || !q36_fits(pk, end * D * F4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.dim = (uint32_t)dim; a.rhalf = (uint32_t)half; a.k0 = (uint32_t)ratio; a.k1 = (uint32_t)first; a.eps = eps;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_QSA_POOL);
        q36_bind(e, ik, 0); q36_bind(e, w, 1); q36_bind(e, half ? rot : w, 2); q36_bind(e, pk, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q38_tg(e, (uint64_t)blocks, 256);
    }
    return 1;
}

int q38k_qsa_score(q36_tensor *sc, q36_tensor *iq, q36_tensor *pk, int row0, int rows, int heads, int dim, int pos,
                   int ratio, int take, int sc_stride, float scale) {
    uint64_t D = (uint64_t)dim, R = (uint64_t)rows, nb = ((uint64_t)pos + R) / (uint64_t)(ratio > 0 ? ratio : 1);
    if (rows < 1 || row0 < 0 || pos < 0 || ratio < 1 || take < 1 || heads < 1 || dim < 1 ||
        (uint64_t)heads * D > 4096 || (uint64_t)sc_stride < nb || !q36_fits(iq, ((uint64_t)row0 + R) * heads * D * F4) ||
        !q36_fits(pk, nb * D * F4) || !q36_fits(sc, R * sc_stride * F4)) return 0;
    if (nb <= (uint64_t)take) return 1;   /* no row selects */
    @autoreleasepool {
        q38_args a = {0};
        a.dim = (uint32_t)dim; a.k0 = (uint32_t)heads; a.c0 = scale; a.pos = (uint32_t)pos; a.in = (uint32_t)ratio;
        a.k1 = (uint32_t)take; a.out = (uint32_t)sc_stride; a.rows = (uint32_t)rows;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_QSA_SCORE);
        q36_bind_at(e, iq, (uint64_t)row0 * heads * D * F4, 0); q36_bind(e, pk, 1); q36_bind(e, sc, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((nb + 255) / 256, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return 1;
}

int q38k_qsa_select(q36_tensor *sel, q36_tensor *sc, int rows, int pos, int take, int ratio, int sc_stride,
                    int sel_stride) {
    uint64_t R = (uint64_t)rows, nb = ((uint64_t)pos + R) / (uint64_t)(ratio > 0 ? ratio : 1);
    if (rows < 1 || pos < 0 || take < 1 || ratio < 1 || (uint64_t)sc_stride < nb ||
        (uint64_t)sel_stride < (uint64_t)take * ratio + ratio - 1 || !q36_fits(sc, R * sc_stride * F4) ||
        !q36_fits(sel, R * sel_stride * 4)) return 0;
    if (nb <= (uint64_t)take) return 1;   /* no row selects */
    @autoreleasepool {
        q38_args a = {0};
        a.k0 = (uint32_t)take; a.k1 = (uint32_t)ratio; a.pos = (uint32_t)pos; a.out = (uint32_t)sc_stride;
        a.mode = (uint32_t)sel_stride;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_QSA_SELECT);
        q36_bind(e, sc, 0); q36_bind(e, sel, 1);
        [e setBytes:&a length:sizeof(a) atIndex:2];
        q38_tg(e, R, 256);
    }
    return 1;
}

int q38k_dn_conv(q36_tensor *y, q36_tensor *ring, q36_tensor *x, q36_tensor *w, q36_tensor *snap, int row0, int rows,
                 int channels, int kernel) {
    uint64_t cd = (uint64_t)channels, ck = (uint64_t)kernel, end = (uint64_t)row0 + (uint64_t)rows;
    if (rows < 1 || row0 < 0 || channels < 1 || kernel < 2 || !q36_fits(x, end * cd * F4) ||
        !q36_fits(w, cd * ck * F4) || !q36_fits(ring, cd * (ck - 1) * F4) || !q36_fits(y, end * cd * F4) ||
        (snap && !q36_fits(snap, cd * (ck - 1) * F4))) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)channels; a.k0 = (uint32_t)kernel; a.rows = (uint32_t)rows; a.flags = snap ? 1u : 0u;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_DN_CONV);
        q36_bind_at(e, x, (uint64_t)row0 * cd * F4, 0); q36_bind(e, w, 1); q36_bind(e, ring, 2);
        q36_bind_at(e, y, (uint64_t)row0 * cd * F4, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q36_bind(e, snap ? snap : ring, 5);
        q36_threads(e, cd);
    }
    return 1;
}

int q38k_dn_rec(q36_tensor *out, q36_tensor *state, q36_tensor *x, q36_tensor *b, q36_tensor *av, q36_tensor *z,
                q36_tensor *alog, q36_tensor *dt, q36_tensor *norm, q36_tensor *snap, int row0, int rows, int vheads,
                int kheads, int kdim, int vdim, int tiled, int a_direct, float eps) {
    uint64_t VH = (uint64_t)vheads, KD = (uint64_t)kdim, VD = (uint64_t)vdim, end = (uint64_t)row0 + (uint64_t)rows;
    uint64_t CD = 2 * (uint64_t)kheads * KD + VH * VD;
    if (rows < 1 || row0 < 0 || vheads < 1 || kheads < 1 || vheads % kheads || kdim < 1 || kdim > 512 || vdim < 1 ||
        vdim > 512 || (vdim & (vdim - 1)) || !q36_fits(x, end * CD * F4) || !q36_fits(b, end * VH * F4) ||
        !q36_fits(av, end * VH * F4) || !q36_fits(z, end * VH * VD * F4) || !q36_fits(alog, VH * F4) ||
        !q36_fits(dt, VH * F4) || !q36_fits(norm, VD * F4) || !q36_fits(state, VH * KD * VD * F4) ||
        !q36_fits(out, end * VH * VD * F4) || (snap && !q36_fits(snap, VH * KD * VD * F4))) return 0;
    @autoreleasepool {
        double one_e6 = 1e-6;   /* the CPU's sums of squares start at the double 1e-6 */
        q38_args a = {0};
        a.heads = (uint32_t)vheads; a.kv = (uint32_t)kheads; a.k0 = (uint32_t)kdim; a.dim = (uint32_t)vdim;
        a.flags = (tiled ? 1u : 0u) | (a_direct ? 2u : 0u) | (snap ? 4u : 0u); a.eps = eps; a.rows = (uint32_t)rows;
        a.c1 = (float)one_e6; a.c2 = (float)(one_e6 - (double)a.c1);
        uint64_t hv = (uint64_t)row0 * VH * F4, vv = (uint64_t)row0 * VH * VD * F4;
        /* a fast prompt's rows: the state in registers (q38_dn_rec_tile: 64 columns a group of 256), the
         * gated norm after (q38_dn_gnorm) */
        if (!g_exact && rows > 8 && !snap && kdim % 4 == 0 && kdim / 4 <= 32 && vdim % 64 == 0 &&
            g_pipe[K_Q38_DN_REC_TILE].maxTotalThreadsPerThreadgroup >= 256) {
            id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_DN_REC_TILE);
            q36_bind_at(e, x, (uint64_t)row0 * CD * F4, 0); q36_bind_at(e, b, hv, 1); q36_bind(e, alog, 3);
            q36_bind(e, dt, 4); q36_bind(e, state, 6); q36_bind_at(e, out, vv, 7);
            [e setBytes:&a length:sizeof(a) atIndex:8];
            q36_bind_at(e, av, hv, 9);
            q38_tg(e, VH * (VD / 64), 256);
            e = q36_encoder(K_Q38_DN_GNORM);
            q36_bind_at(e, out, vv, 0); q36_bind_at(e, z, vv, 1); q36_bind(e, norm, 2);
            [e setBytes:&a length:sizeof(a) atIndex:3];
            q38_tg(e, (uint64_t)rows * VH, 256);
            return 1;
        }
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_DN_REC);
        q36_bind_at(e, x, (uint64_t)row0 * CD * F4, 0); q36_bind_at(e, b, hv, 1); q36_bind_at(e, z, vv, 2);
        q36_bind(e, alog, 3); q36_bind(e, dt, 4); q36_bind(e, norm, 5); q36_bind(e, state, 6);
        q36_bind_at(e, out, vv, 7);
        [e setBytes:&a length:sizeof(a) atIndex:8];
        q36_bind_at(e, av, hv, 9); q36_bind(e, snap ? snap : state, 10);
        q38_tg(e, VH, VD);
    }
    return 1;
}

int q38k_ple_gate(q36_tensor *gated, q36_tensor *normv, q36_tensor *kn, q36_tensor *qn, q36_tensor *keys,
                  q36_tensor *hyper, q36_tensor *value, q36_tensor *nk, q36_tensor *nq, q36_tensor *ncv, int rows,
                  int streams, int hidden, float eps) {
    uint64_t W = (uint64_t)streams * hidden, R = (uint64_t)rows;
    if (rows < 1 || streams < 1 || hidden < 1 || !q36_fits(keys, R * W * F4) || !q36_fits(hyper, R * W * F4) ||
        !q36_fits(value, R * hidden * F4) || !q36_fits(nk, W * F4) || !q36_fits(nq, W * F4) || !q36_fits(ncv, W * F4) ||
        !q36_fits(gated, R * W * F4) || !q36_fits(normv, R * W * F4) || !q36_fits(kn, R * W * F4) ||
        !q36_fits(qn, R * W * F4) || (kn->offset | qn->offset) % 16 || hidden % 4) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)hidden; a.k0 = (uint32_t)streams; a.eps = eps;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_PLE_GATE);
        q36_bind(e, keys, 0); q36_bind(e, hyper, 1); q36_bind(e, value, 2); q36_bind(e, nk, 3); q36_bind(e, nq, 4);
        q36_bind(e, ncv, 5); q36_bind(e, gated, 6); q36_bind(e, normv, 7); q36_bind(e, kn, 8); q36_bind(e, qn, 9);
        [e setBytes:&a length:sizeof(a) atIndex:10];
        q38_tg(e, R * (uint64_t)streams, 256);
    }
    return 1;
}

int q38k_ple_conv(q36_tensor *hyper, q36_tensor *ring, q36_tensor *gated, q36_tensor *normv, q36_tensor *conv,
                  q36_tensor *snap, int row0, int rows, int width, int kernel, int ngram) {
    uint64_t W = (uint64_t)width, SL = (uint64_t)(kernel - 1) * (uint64_t)ngram, end = (uint64_t)row0 + (uint64_t)rows;
    if (rows < 1 || row0 < 0 || width < 1 || kernel < 2 || ngram < 1 || !q36_fits(gated, end * W * F4) ||
        !q36_fits(normv, end * W * F4) || !q36_fits(conv, W * kernel * F4) || !q36_fits(ring, W * SL * F4) ||
        !q36_fits(hyper, end * W * F4) || (snap && !q36_fits(snap, W * SL * F4))) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)width; a.k0 = (uint32_t)kernel; a.k1 = (uint32_t)ngram; a.k2 = (uint32_t)SL;
        a.rows = (uint32_t)rows; a.flags = snap ? 1u : 0u;
        uint64_t at = (uint64_t)row0 * W * F4;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_PLE_CONV);
        q36_bind_at(e, gated, at, 0); q36_bind_at(e, normv, at, 1); q36_bind(e, conv, 2); q36_bind(e, ring, 3);
        q36_bind_at(e, hyper, at, 4);
        [e setBytes:&a length:sizeof(a) atIndex:5];
        q36_bind(e, snap ? snap : ring, 6);
        q36_threads(e, W);
    }
    return 1;
}

/* qwen38's routing on the GPU (q38_route): the choices and gates of `rows` rows of router logits, q38_route_row's
 * bits; with present, a choice not present sets the gate (status) with the layer; guess: the ids of the topk
 * largest logits only. */
int q38k_route(q36_tensor *ids, q36_tensor *gates, q36_tensor *lg, q36_tensor *present, q36_tensor *status, int rows,
               int experts, int topk, int norm_topk, int base, int layer, int guess) {
    uint64_t R = (uint64_t)rows;
    if (rows < 1 || experts < 1 || experts > 512 || topk < 1 || topk > (guess ? 16 : 8) || topk > experts || base < 0 ||
        layer < 0 ||
        !q36_fits(lg, R * experts * F4) || !q36_fits(ids, R * topk * 4) || (!guess && !q36_fits(gates, R * topk * F4)) ||
        (present && (!q36_fits(present, (uint64_t)base + experts) || !q36_fits(status, 8)))) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)experts; a.k0 = (uint32_t)topk; a.k1 = (uint32_t)base; a.k2 = (uint32_t)layer;
        a.mode = norm_topk ? 1u : 0u; a.flags = present ? 1u : 0u; a.rows = (uint32_t)rows;
        id<MTLComputeCommandEncoder> e = q36_encoder(guess ? K_Q38_ROUTE_GUESS : K_Q38_ROUTE);
        q36_bind(e, lg, 0); q36_bind(e, ids, 1);
        if (!guess) q36_bind(e, gates, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (!guess) { q36_bind(e, present ? present : lg, 4); q36_bind(e, present ? status : lg, 5); }
        q38_tg(e, R, 32);
    }
    return 1;
}

/* The GPU's expf (q38_route's) of n floats, their bits into y: the start's check against the host's. */
int q38k_expf(q36_tensor *y, q36_tensor *x, int n) {
    if (n < 1 || !q36_fits(x, (uint64_t)n * F4) || !q36_fits(y, (uint64_t)n * 4)) return 0;
    @autoreleasepool {
        q38_args a = {0};
        a.n = (uint32_t)n;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_Q38_EXPF);
        q36_bind(e, x, 0); q36_bind(e, y, 1);
        [e setBytes:&a length:sizeof(a) atIndex:2];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}
