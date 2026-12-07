/* qwen38_metal.h -- Qwen3.8 / Qwen4's decode steps on a Mac's GPU (Metal), phase 3.
 *
 * Included by qwen38_core.h in a `make qwen38 METAL=1` build (QWEN38_METAL_GRAPH). It reuses the
 * qwen36 engine's Metal library (qwen36_gpu.h, qwen36_metal.m, metal/qwen36.metal) unchanged, and
 * adds the q38_ kernels there (the hyper-connections, DeltaNet, attention and PLE of one row, each
 * keeping the arithmetic of the qwen38_core.h function it names).
 *
 * What runs where, per decode step (S == 1), q38m_forward:
 *   host: the token's embedding (the four streams), the RoPE angles of the position, the PLE's
 *         n-gram rows (q38m_ple_rows, as the Vulkan chain's q38c_ple_rows), and at every layer
 *         the routing: the softmax and top-k of the router's logits (q38_route_row, the CPU's
 *         own), and the chosen experts in the expert cache (q38_expert_get_batch: a miss is read
 *         from the GGUF as on the CPU);
 *   GPU:  every layer's HC reads and applies, the PLE gate and convolution, DeltaNet (its state
 *         and convolution rings stay on the GPU), the attention with QSA's selection (below),
 *         the router's logits, the shared expert and its gate, the routed experts (q36_expert_gate_up_gq and
 *         q36_expert_down_gq on the cache's slots, their gated sum in the HC apply), the final HC
 *         read and lm_head.
 *   One wait a layer: the GPU stops after the router's logits; while the CPU picks and loads the
 *   experts the GPU computes the shared expert; the routed experts are encoded with the next
 *   layer, which starts with the combination.
 * The expert cache is the CPU engine's (a cache per layer, its LRU and its loader), its slots cut
 * from the Metal heaps the qwen36 graph's cache uses (q38m_slot_storage): the file's blocks, read
 * once, by the CPU's code and the GPU's kernels alike. Q38_METAL_EXPERTS=0 (or a model or cache the
 * kernels do not take) leaves the routed experts to the CPU as in phase 1 (q38_moe_ex,
 * routed_only = 1).
 * Declined (0: the CPU runs the step, the GPU's state synced back first): prompts and verifies
 * (S > 1), several conversations (KV_SLOTS), pictures, a row past the host's KV rows, and
 * Q38_METAL_DECLINE_EVERY's steps (a test of the hand-off). The host is the truth after a CPU
 * step: the next GPU step uploads the DeltaNet and PLE state and the KV rows it lacks.
 *
 * The attention (q38_attention, one row at pos): while the row sees every block (pos + 1 <
 * budget + R: blocks <= budget / R) it attends to rows 0 .. pos (q38_attn_decode in position
 * order). Past that, QSA's selection on the GPU: the index key of the row goes into the index-key
 * cache (q38_idx_prep, with the index queries normed and turned); every complete block's key (the
 * mean of its R index keys, normed, turned at its first position) is made once, when a step
 * completes the block, and kept (bk, pk_valid[i] blocks made: q38_qsa_pool); the blocks' scores
 * (q38_qsa_score: the CPU's q38_dot8, its ReLU sum and its division, in its order, so its bits),
 * the budget / R best blocks by q38_block_desc's rule, equal scores the lower block
 * (q38_qsa_select: a radix select), their positions and the tail's listed for q38_attn_decode.
 * Q38_METAL_QSA_CHECK=1 recomputes every selection on the host with the CPU's code from the GPU's
 * index rows and counts what differs (the exit line).
 *
 * The KV rows: ensure_kv allocates the host's K, V and index-key rows page aligned in this build
 * (q38_kv_falloc) and the GPU wraps them (q36_tensor_wrap): one copy, written by whichever runs the
 * step, as large as the context the engine was started with. Rows the host allocated otherwise
 * are mirrored in Metal buffers of the same shape instead, kv_valid[i] saying how many of layer i's
 * rows the GPU holds as the host does: the host's are written at the end of every GPU step, the
 * GPU's uploaded before one.
 *
 * State between the two: dn_where says where the newest DeltaNet/PLE state is (as the Vulkan
 * chain's), kv_valid[i] the KV rows (above), pk_valid[i] the block keys made from rows the host
 * still holds. The weights the GPU reads are the host's own bytes moved into Metal buffers once
 * (q38m_adopt): no second copy, and the CPU keeps using them. */
#ifndef QWEN38_METAL_H
#define QWEN38_METAL_H
#include "qwen36_gpu.h"

enum { Q38M_HOST = 0, Q38M_BOTH = 1, Q38M_DEV = 2 };
enum { Q38M_GQ = 1, Q38M_F32, Q38M_I8 };
/* a matrix as the GPU reads it: a GGUF's blocks (type), floats, or int8 rows with a scale each */
typedef struct { q36_tensor *t, *sc; int kind, type, in, out; } Q38mW;
typedef struct { q36_tensor *norm; Q38mW down, up, inject; } Q38mGr;
typedef struct {
    Q38mGr ag, mg;
    Q38mW q, k, v, o, ik;                     /* attention; ik: the indexer's key rows of idx_qk */
    q36_tensor *qn, *kn, *iqn, *ikn;          /* norms: query, key, index query, index key */
    /* the KV rows ([kv][cap][dim]) and the index keys ([cap][idx_dim]): the host's wrapped, or a
     * mirror (wrapped 0); hk, hv, hik and hcap: the host's arrays they stand for */
    q36_tensor *kc, *vc, *ikc;
    const float *hk, *hv, *hik;
    int hcap, wrapped;
    /* QSA: bk: the block keys [cap / R][idx_dim], the indexer's rows of the step ((IQ + 1) x idx_dim),
     * the index queries normed and turned (IQ x idx_dim), the blocks' scores, the list of positions */
    q36_tensor *bk, *ip, *iq, *sc, *sel;
    Q38mW qkv, z, b, a, out;                   /* DeltaNet */
    q36_tensor *conv, *alog, *dt, *norm, *state, *ring, *ab_b, *ab_a;
    Q38mW router, sg, su, sd, sgate;           /* the MoE's dense part; sgate: the shared gate, 1 x H */
    Q38mW pk, pv;                              /* the PLE layer's projections */
    q36_tensor *pnk, *pnq, *pncv, *pconv;
} Q38mLayer;

typedef struct {
    int on, failed;
    int dn_where, host_zero;
    int *kv_valid, *pk_valid;
    q36_tensor *rotb;                          /* (cos, sin) of every block's first position */
    int rotb_n, rotb_cap;                      /* blocks of rotb filled, its capacity */
    float **own;                               /* [3 layers]: the K, V, IK rows q38_kv_falloc made */
    int own_cap;                               /* their rows a layer */
    unsigned long long qsa_layers, check_layers, check_sel, check_scores, check_scores_n, check_keys,
                       check_keys_n, check_queries, check_ties;   /* layer steps with QSA's selection; Q38_METAL_QSA_CHECK */
    int check, no_wrap;                        /* Q38_METAL_QSA_CHECK=1; Q38_METAL_KV_WRAP=0: mirrors */
    double kv_bytes[2];                        /* the KV rows bound last: wrapped, mirrored */
    Q38mLayer *L;
    Q38mGr fg;
    Q38mW head;
    q36_tensor *hyper, *hn, *low, *mix, *mixed, *inja, *injm, *blk, *q, *k, *v, *qo, *heads;
    q36_tensor *qkv, *z, *ab, *convo, *dny, *lg, *sgv, *suv, *shv, *ds, *sgd, *routed;
    q36_tensor *emb, *keys, *val, *gated, *normv, *pkn, *pqn, *pring, *rot, *logits;
    q36_tensor *att_sc, *att_part;             /* q38k_attn_decode's scratch: the scores, the chunks' sums */
    float *host_routed;
    /* the routed experts on the GPU (experts_on): the pairs (choice k -> its slot), gate-up's rows
     * (K x inter), down's (K x hidden), the gates (K); the three types of every layer */
    int experts_on;
    q36_tensor *pairs, *eh, *ey, *ew;
    q36_gq_experts *et;
    float *lgh;                                /* the router's logits, routed on the host */
    size_t expert_bytes;                       /* the slots cut from the Metal heaps */
    unsigned long long moe_gpu, moe_cpu;       /* layers whose routed experts ran on the GPU, on the CPU */
    int decline_every;                         /* Q38_METAL_DECLINE_EVERY */
    unsigned long long steps, declined, decode_asked;
    double t_step, t_wait, t_moe, gpu_ms;     /* gpu_ms: the GPU's own time of the batches (QWEN38_METAL_PROFILE) */
    int profile;              /* seconds: GPU steps, waiting on the GPU, the CPU's routed experts (with
                               * experts_on: their choice and loads) */
    double gpu_bytes;
    float *step_ms;                            /* QWEN38_METAL_PROFILE: every GPU step's time */
    int step_n, step_cap;
} Q38Metal;
static Q38Metal g_q38m;

/* ---- weights ----------------------------------------------------------------------------- */
/* A tensor of a host array: the bytes moved into a Metal buffer the host then reads them from
 * (the weight's data pointer moves with them; the buffer lives as long as the process). A
 * borrowed array is copied. */
static q36_tensor *q38m_adopt(void **data, int *owns, size_t bytes) {
    q36_tensor *t = q36_tensor_new(bytes);
    if (!t) return NULL;
    memcpy(q36_tensor_data(t), *data, bytes);
    g_q38m.gpu_bytes += (double)bytes;
    if (owns && *owns) {
        free(*data);
        *data = q36_tensor_data(t);
        *owns = 0;
    }
    return t;
}
static q36_tensor *q38m_vec(const float *v, size_t n) {
    if (!v) return NULL;
    g_q38m.gpu_bytes += (double)n * sizeof(float);
    return q36_tensor_upload(v, n * sizeof(float));
}
/* Rows [row0, row0 + rows) of w (all of them: rows 0) as the GPU reads them; 0 for a kind it does
 * not take (the caller turns the path off). */
static int q38m_weight(Q38mW *g, Q38Weight *w, int row0, int rows, const char **why) {
    memset(g, 0, sizeof *g);
    if (!rows) rows = w->rows;
    g->in = w->cols; g->out = rows;
    if (w->q4 || w->gpu) { *why = "a matrix in a CPU-only or CUDA form (Q38_TRUNK_CPU_INT4)"; return 0; }
    if (w->q8) {   /* the CPU's int8 trunk rows (Q38_TRUNK_CPU_INT8): one scale a row */
        if (w->q8r16) { *why = "int8 trunk rows interleaved for the CPU"; return 0; }
        g->kind = Q38M_I8;
        g->t = q36_tensor_upload(w->q8 + (size_t)row0 * w->cols, (size_t)rows * w->cols);
        g->sc = q36_tensor_upload(w->q8sc + row0, (size_t)rows * sizeof(float));
        g_q38m.gpu_bytes += (double)rows * w->cols + rows * 4.0;
        return g->t && g->sc;
    }
    if (!w->data) { *why = "a matrix without host rows"; return 0; }
    q36_tensor *full = NULL;
    size_t rb = 0;
    if (w->kind == Q38_WEIGHT_GGML) {
        rb = (size_t)q36_gq_row_bytes(w->gq_type, w->cols);
        if (!rb) { *why = "a GGUF type or shape the Metal kernels do not take"; return 0; }
        g->kind = Q38M_GQ; g->type = w->gq_type;
        int owns = w->owns_data;
        full = q38m_adopt(&w->data, &owns, rb * (size_t)w->rows);
        w->owns_data = owns;
    } else if (w->kind == Q38_WEIGHT_F32) {
        rb = (size_t)w->cols * sizeof(float);
        g->kind = Q38M_F32;
        int owns = w->owns_data;
        full = q38m_adopt(&w->data, &owns, rb * (size_t)w->rows);
        w->owns_data = owns;
    } else if (w->kind == Q38_WEIGHT_BF16) {   /* floats for the GPU; the CPU keeps its BF16 */
        rb = (size_t)w->cols * sizeof(float);
        g->kind = Q38M_F32;
        full = q36_tensor_new(rb * (size_t)w->rows);
        if (full) {
            const uint16_t *s = (const uint16_t *)w->data;
            float *d = (float *)q36_tensor_data(full);
            for (int64_t i = 0; i < (int64_t)w->rows * w->cols; i++) d[i] = bf16_to_f32(s[i]);
            g_q38m.gpu_bytes += (double)rb * w->rows;
        }
    } else { *why = "a weight kind the Metal kernels do not take"; return 0; }
    if (!full) { *why = "out of GPU memory for the weights"; return 0; }
    if (row0 == 0 && rows == w->rows) { g->t = full; return 1; }
    g->t = q36_tensor_view(full, rb * (size_t)row0, rb * (size_t)rows);
    return g->t != NULL;
}
/* a float vector as a 1 x n matrix (the shared expert's gate) */
static int q38m_rowvec(Q38mW *g, const float *v, int n) {
    memset(g, 0, sizeof *g);
    g->kind = Q38M_F32; g->in = n; g->out = 1;
    g->t = q38m_vec(v, (size_t)n);
    return g->t != NULL;
}
static int q38m_gr(Q38mGr *g, GatedResidual *r, int width, int inject, const char **why) {
    g->norm = q38m_vec(r->norm, (size_t)width);
    return g->norm && q38m_weight(&g->down, &r->down, 0, 0, why) && q38m_weight(&g->up, &r->up, 0, 0, why) &&
           (!inject || q38m_weight(&g->inject, &r->inject, 0, 0, why));
}

/* y = w x, one row */
static int q38m_mm(q36_tensor *y, q36_tensor *x, const Q38mW *w) {
    if (w->kind == Q38M_GQ) return q36_dot_gq(y, x, w->t, w->type, 1.f, 1, w->in, w->out);
    if (w->kind == Q38M_F32) return q38k_dot_f32(y, x, w->t, w->in, w->out);
    if (w->kind == Q38M_I8) return q36_dot_i8(y, x, w->t, w->sc, 1, w->in, w->out);
    return 0;
}

static void q38m_report(void) {
    if (!g_q38m.on && !g_q38m.steps && !g_q38m.declined) return;
    fprintf(stderr, "[qwen38-metal] decode steps on the GPU: %llu (declined: %llu)\n", g_q38m.steps, g_q38m.declined);
    if (g_q38m.steps)
        fprintf(stderr, "[qwen38-metal] a GPU step: %.1f ms, of which %.1f ms waiting on the GPU and %.1f ms the CPU's %s\n",
                1e3 * g_q38m.t_step / g_q38m.steps, 1e3 * g_q38m.t_wait / g_q38m.steps, 1e3 * g_q38m.t_moe / g_q38m.steps,
                g_q38m.experts_on ? "choice and loads of the routed experts" : "routed experts");
    if (g_q38m.experts_on)
        fprintf(stderr, "[qwen38-metal] routed experts of %llu layers on the GPU, %llu on the CPU; %.2f GiB of expert "
                        "slots in Metal heaps\n", g_q38m.moe_gpu, g_q38m.moe_cpu,
                (double)g_q38m.expert_bytes / 1073741824.0);
    if (g_q38m.steps && g_q38m.profile)
        fprintf(stderr, "[qwen38-metal] the GPU's own time a step: %.1f ms\n", g_q38m.gpu_ms / g_q38m.steps);
    if (g_q38m.step_n >= 4) {   /* the first steps against the rest (a prompt's state and slots taken up) */
        int n = g_q38m.step_n, h = n / 2;
        double late = 0;
        for (int i = h; i < n; i++) late += g_q38m.step_ms[i];
        fprintf(stderr, "[qwen38-metal] GPU steps: the first three %.1f, %.1f and %.1f ms; the last %d %.1f ms each\n",
                g_q38m.step_ms[0], g_q38m.step_ms[1], g_q38m.step_ms[2], n - h, late / (n - h));
    }
    if (g_q38m.qsa_layers)
        fprintf(stderr, "[qwen38-metal] QSA's selection on the GPU: %llu layer steps\n", g_q38m.qsa_layers);
    if (g_q38m.check)
        fprintf(stderr, "[qwen38-metal] QSA check: %llu selections, %llu differ from the CPU's, %llu cut through equal "
                        "scores; scores: %llu of %llu differ in bits; block keys: %llu of %llu; index queries: %llu "
                        "layers differ\n",
                g_q38m.check_layers, g_q38m.check_sel, g_q38m.check_ties, g_q38m.check_scores, g_q38m.check_scores_n,
                g_q38m.check_keys, g_q38m.check_keys_n, g_q38m.check_queries);
    if (g_q38m.kv_bytes[0] + g_q38m.kv_bytes[1] > 0)
        fprintf(stderr, "[qwen38-metal] KV rows on the GPU: %.1f MiB the host's own (wrapped), %.1f MiB mirrored\n",
                g_q38m.kv_bytes[0] / 1048576.0, g_q38m.kv_bytes[1] / 1048576.0);
}

/* ---- the routed experts on the GPU ------------------------------------------------------ */
/* The three types of a GGUF layer's expert tensors as the GPU kernels take them, 0 with why not. */
static int q38m_expert_types(Model *m, int layer, q36_gq_experts *t, const char **why) {
    const Cfg *c = &m->c;
    const int os[3] = {c->inter, c->inter, c->hidden}, is[3] = {c->hidden, c->hidden, c->inter};
    const gguf_tensor *gt[3];
    q38_gg_expert_tensors(m, layer, gt);
    int ty[3];
    for (int k = 0; k < 3; k++) {
        ty[k] = gt[k]->type;
        if (q38_gg_held_type(ty[k], os[k], is[k]) != ty[k]) { *why = "experts held interleaved for the CPU"; return 0; }
        uint64_t rb = q36_gq_row_bytes(ty[k], is[k]);
        if (!rb || (int64_t)rb != gq_row_bytes(ty[k], is[k])) { *why = "an expert type the Metal kernels do not take"; return 0; }
    }
    memset(t, 0, sizeof *t);
    t->gate = ty[0]; t->up = ty[1]; t->down = ty[2];
    for (int k = 0; k < 8; k++) t->sg[k] = t->su[k] = t->sd[k] = 1.f;   /* no ".scale" companions in a GGUF */
    return 1;
}

/* Whether the routed experts go to the GPU (experts_on), and their buffers; 0 when out of memory
 * (the path stays off). Before the first expert is loaded: from then on every slot of the cache is
 * cut from the Metal heaps (q38m_slot_storage). */
static int q38m_experts_start(Model *m) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int K = c->topk;
    const char *ev = getenv("Q38_METAL_EXPERTS"), *why = NULL;
    if (ev && *ev && !atoi(ev)) why = "Q38_METAL_EXPERTS=0";
    else if (!g_q38_gguf) why = "not a GGUF's experts";
    else if (K < 1 || K > 8) why = "more than 8 experts a token";
    g->et = why ? NULL : (q36_gq_experts *)calloc((size_t)c->layers, sizeof(q36_gq_experts));
    for (int i = 0; !why && i < c->layers; i++) {
        if (!g->et) why = "out of memory";
        else if (m->cache[i].cap < K) why = "an expert cache smaller than the experts of a token";
        else q38m_expert_types(m, i, &g->et[i], &why);
    }
    if (why) {
        free(g->et); g->et = NULL;
        fprintf(stderr, "[qwen38-metal] the routed experts stay on the CPU: %s\n", why);
        return 1;
    }
    g->pairs = q36_tensor_new((size_t)K * 4);
    g->eh = q36_tensor_new((size_t)K * c->inter * sizeof(float));
    g->ey = q36_tensor_new((size_t)K * c->hidden * sizeof(float));
    g->ew = q36_tensor_new((size_t)K * sizeof(float));
    g->lgh = falloc(c->experts);
    if (!g->pairs || !g->eh || !g->ey || !g->ew) {
        fprintf(stderr, "[qwen38-metal] off: out of GPU memory for the routed experts\n");
        return 0;
    }
    g->experts_on = 1;
    /* the heaps kept resident for the queue (QWEN36_SLOT_RESIDENCY, on unless 0): measured on the qwen36
     * graph, without it macOS made them resident again for every batch under memory pressure */
    q36_slot_residency();
    return 1;
}

/* The loader's hook (q38_gg_read_expert, before an expert is read into slot s): with the routed experts
 * on the GPU, a slot without storage gets gate | up | down as one buffer cut from the Metal heaps
 * (q36_tensor_new_pooled), the three weights pointing into it, the file's blocks as they are (the
 * layout q36_expert_*_gq read). A slot keeps it for good: an expert read into it later lands there.
 * From a parallel batch too: the pool takes a lock, a slot is one job's. A slot that gets none stays
 * on the host (mtl NULL), and its layer's experts run on the CPU while it is chosen. */
static void q38m_slot_storage(Model *m, const gguf_tensor *const t[3], Slot *s) {
    if (!g_q38m.experts_on || s->mtl) return;
    const Cfg *c = &m->c;
    const int os[3] = {c->inter, c->inter, c->hidden}, is[3] = {c->hidden, c->hidden, c->inter};
    size_t bytes[3], total = 0;
    for (int k = 0; k < 3; k++) {
        if (q38_gg_held_type(t[k]->type, os[k], is[k]) != t[k]->type) return;
        uint64_t rb = q36_gq_row_bytes(t[k]->type, is[k]);
        if (!rb) return;
        bytes[k] = (size_t)rb * os[k];
        total += bytes[k];
    }
    q36_tensor *b = q36_tensor_new_pooled(total);
    if (!b) return;
    uint8_t *p = (uint8_t *)q36_tensor_data(b);
    Q38Weight *dst[3] = {&s->gate, &s->up, &s->down};
    for (int k = 0; k < 3; k++) {
        Q38Weight *w = dst[k];
        q38_weight_free(w);   /* zeroes it */
        w->data = p; w->owns_data = 0;
        w->kind = Q38_WEIGHT_GGML; w->gq_type = t[k]->type; w->rows = os[k]; w->cols = is[k];
        w->elements = (int64_t)os[k] * is[k];
        p += bytes[k];
    }
    s->mtl = b;
    __atomic_fetch_add(&g_q38m.expert_bytes, total, __ATOMIC_RELAXED);
}

/* Layer `layer`'s routed experts after its router's logits are in (g->lg): routed on the host as the
 * CPU routes a decode row, the chosen experts in the cache (a miss read from the file), and gate-up
 * and down encoded on their slots; the gated sum follows in the next HC apply (q38k_hc_apply_moe).
 * 1 done, 0 left to the CPU (a cache under the top-k, a slot on the host) with nothing encoded,
 * -1 a kernel refused. */
static int q38m_experts(Model *m, int layer) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int H = c->hidden, I = c->inter, K = c->topk;
    if (m->cache[layer].cap < K) return 0;   /* the RAM floor froze the cache under the top-k */
    memcpy(g->lgh, q36_tensor_data(g->lg), (size_t)c->experts * sizeof(float));
    int idx[8], at[8], uniq[8], nu = 0;
    float gates[8];
    q38_route_row(m, layer, g->lgh, idx, gates);
    rt_route(layer, 0, idx, gates, K);
    rt_trace_end();
    for (int z = 0; z < K; z++) {
        int j = 0;
        while (j < nu && uniq[j] != idx[z]) j++;
        if (j == nu) uniq[nu++] = idx[z];
        at[z] = j;
    }
    Slot *slot[8];
    if (nu < 2 || !q38_expert_get_batch(m, layer, uniq, nu, slot))
        for (int j = 0; j < nu; j++) slot[j] = q38_expert_get(m, layer, uniq[j]);   /* cap >= K: none evicts another */
    q36_tensor *bind[8] = {0};
    for (int j = 0; j < nu; j++)
        if (!(bind[j] = (q36_tensor *)slot[j]->mtl)) return 0;
    uint32_t *pairs = (uint32_t *)q36_tensor_data(g->pairs);
    float *w = (float *)q36_tensor_data(g->ew);
    for (int z = 0; z < K; z++) { pairs[z] = ((uint32_t)at[z] << 28) | (uint32_t)z; w[z] = gates[z]; }
    const q36_gq_experts *t = &g->et[layer];
    return q36_expert_gate_up_gq(g->eh, g->mixed, g->pairs, 0, K, bind, 1, H, I, K, t) &&
           q36_expert_down_gq(g->ey, g->eh, g->pairs, 0, K, bind, 1, H, I, K, t) ? 1 : -1;
}

/* The path on, or the reason it is not. Called once by qwen38.c's main after the weights are in
 * their final form (the int8 trunk made), before anything interleaves them for the CPU. */
static void q38m_start(Model *m) {
    Q38Metal *g = &g_q38m;
    const char *opt = getenv("COLI_METAL");
    if (opt && !atoi(opt)) { fprintf(stderr, "[qwen38-metal] off: COLI_METAL=%s\n", opt); return; }
    Cfg *c = &m->c;
    int H = c->hidden, W = c->hc_width, C = c->hc_count, R = c->hc_rank, D = c->head_dim;
    const char *why = NULL;
    if (m->range_begin != 0 || m->range_end != c->layers) why = "a part of the layers";
    else if (g_q38_mux_slots > 1) why = "KV_SLOTS > 1 (several conversations)";
    else if (W != C * H || D > 512 || c->rotary_dim > D || c->q_heads % c->kv_heads || c->q_heads / c->kv_heads > 16)
        why = "attention or stream shape";
    else if (c->dn_kdim > 512 || c->dn_vdim > 512 || (c->dn_vdim & (c->dn_vdim - 1)) ||
             c->dn_vheads % c->dn_kheads) why = "DeltaNet shape";
    else if (c->ple_layer >= 0 && c->ple_dim != c->ngram_heads * c->ngram_head_dim) why = "PLE shape";
    else if (c->idx_budget < 1 || c->idx_ratio < 1 || c->idx_kheads != 1 || c->idx_dim > 512 ||
             c->idx_qheads * c->idx_dim > 4096 || c->rotary_dim > c->idx_dim) why = "indexer shape";
    else if (!q36_gpu_init()) why = "no usable Metal device";
    if (why) { fprintf(stderr, "[qwen38-metal] off: %s\n", why); return; }
    double t0 = now_s();
    g->L = (Q38mLayer *)calloc((size_t)c->layers, sizeof(Q38mLayer));
    g->kv_valid = (int *)calloc((size_t)c->layers, sizeof(int));
    g->pk_valid = (int *)calloc((size_t)c->layers, sizeof(int));
    g->host_routed = falloc(H);
    int ok = g->L && g->kv_valid && g->pk_valid;
    int V = c->dn_vheads * c->dn_vdim, CD = c->dn_conv_dim, KVD = c->kv_heads * D, QD = c->q_heads * D;
    int IQ = c->idx_qheads, ID = c->idx_dim, SL = (c->ple_convk - 1) * c->ngram_size;
    for (int i = 0; ok && i < c->layers; i++) {
        Layer *l = &m->L[i]; Q38mLayer *L = &g->L[i];
        ok = q38m_gr(&L->ag, &l->attn_gr, W, 1, &why) && q38m_gr(&L->mg, &l->mlp_gr, W, 1, &why) &&
             q38m_weight(&L->router, &l->router, 0, 0, &why) && q38m_weight(&L->sg, &l->sh_g, 0, 0, &why) &&
             q38m_weight(&L->su, &l->sh_u, 0, 0, &why) && q38m_weight(&L->sd, &l->sh_d, 0, 0, &why) &&
             q38m_rowvec(&L->sgate, l->sh_gate, H);
        if (ok && c->is_attn[i]) {   /* the KV rows come with the host's (q38m_kv_bind) */
            ok = q38m_weight(&L->q, &l->q, 0, 0, &why) && q38m_weight(&L->k, &l->k, 0, 0, &why) &&
                 q38m_weight(&L->v, &l->v, 0, 0, &why) && q38m_weight(&L->o, &l->o, 0, 0, &why) &&
                 q38m_weight(&L->ik, &l->idx_qk, 0, 0, &why) &&
                 (L->qn = q38m_vec(l->qn, (size_t)D)) && (L->kn = q38m_vec(l->kn, (size_t)D)) &&
                 (L->iqn = q38m_vec(l->idx_qn, (size_t)ID)) && (L->ikn = q38m_vec(l->idx_kn, (size_t)ID)) &&
                 (L->ip = q36_tensor_new((size_t)(IQ + 1) * ID * 4)) && (L->iq = q36_tensor_new((size_t)IQ * ID * 4)) &&
                 (L->sel = q36_tensor_new((size_t)(c->idx_budget + c->idx_ratio) * 4));
        } else if (ok) {
            size_t ns = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nr = (size_t)CD * (c->dn_convk - 1);
            ok = q38m_weight(&L->qkv, &l->dn_qkv, 0, 0, &why) && q38m_weight(&L->z, &l->dn_z, 0, 0, &why) &&
                 q38m_weight(&L->b, &l->dn_b, 0, 0, &why) && q38m_weight(&L->a, &l->dn_a, 0, 0, &why) &&
                 q38m_weight(&L->out, &l->dn_out, 0, 0, &why) &&
                 (L->conv = q38m_vec(l->dn_conv, (size_t)CD * c->dn_convk)) &&
                 (L->alog = q38m_vec(l->dn_alog, (size_t)c->dn_vheads)) &&
                 (L->dt = q38m_vec(l->dn_dtbias, (size_t)c->dn_vheads)) &&
                 (L->norm = q38m_vec(l->dn_norm, (size_t)c->dn_vdim)) &&
                 (L->state = q36_tensor_new(ns * sizeof(float))) && (L->ring = q36_tensor_new(nr * sizeof(float)));
            g->gpu_bytes += (double)(ns + nr) * sizeof(float);
        }
        if (ok && i == c->ple_layer)
            ok = q38m_weight(&L->pk, &l->ple_key, 0, 0, &why) && q38m_weight(&L->pv, &l->ple_value, 0, 0, &why) &&
                 (L->pnk = q38m_vec(l->ple_norm_key, (size_t)W)) && (L->pnq = q38m_vec(l->ple_norm_query, (size_t)W)) &&
                 (L->pncv = q38m_vec(l->ple_norm_conv, (size_t)W)) &&
                 (L->pconv = q38m_vec(l->ple_conv, (size_t)W * c->ple_convk));
        if (!ok && !why) why = "out of GPU memory";
    }
    ok = ok && q38m_gr(&g->fg, &m->final_gr, W, 0, &why) && q38m_weight(&g->head, &m->lm_head, 0, 0, &why);
#define Q38M_T(f, n) (ok = ok && (g->f = q36_tensor_new((size_t)(n) * sizeof(float))) != NULL)
    Q38M_T(hyper, W); Q38M_T(hn, W); Q38M_T(low, R); Q38M_T(mix, W); Q38M_T(mixed, H); Q38M_T(inja, C);
    Q38M_T(injm, C); Q38M_T(blk, H); Q38M_T(q, 2 * QD); Q38M_T(k, KVD); Q38M_T(v, KVD); Q38M_T(qo, QD);
    Q38M_T(heads, QD); Q38M_T(qkv, CD); Q38M_T(z, V); Q38M_T(ab, 2 * c->dn_vheads); Q38M_T(convo, CD);
    Q38M_T(dny, V); Q38M_T(lg, c->experts); Q38M_T(sgv, c->shared_inter); Q38M_T(suv, c->shared_inter);
    Q38M_T(shv, c->shared_inter); Q38M_T(ds, H); Q38M_T(sgd, 4); Q38M_T(routed, H);
    Q38M_T(emb, c->ple_dim > 0 ? c->ple_dim : 1); Q38M_T(keys, W); Q38M_T(val, H); Q38M_T(gated, W);
    Q38M_T(normv, W); Q38M_T(pkn, W); Q38M_T(pqn, W); Q38M_T(pring, (size_t)W * (SL > 0 ? SL : 1));
    Q38M_T(rot, c->rotary_dim > 0 ? c->rotary_dim : 2); Q38M_T(logits, c->vocab);
    Q38M_T(att_sc, (size_t)c->q_heads * Q38_ATTN_ROWS);
    Q38M_T(att_part, (size_t)(Q38_ATTN_ROWS / Q38_ATTN_CHUNK) * QD);
#undef Q38M_T
    for (int i = 0; ok && i < c->layers; i++) {
        Q38mLayer *L = &g->L[i];
        if (!c->is_attn[i])
            ok = (L->ab_b = q36_tensor_view(g->ab, 0, (size_t)c->dn_vheads * 4)) &&
                 (L->ab_a = q36_tensor_view(g->ab, (size_t)c->dn_vheads * 4, (size_t)c->dn_vheads * 4));
    }
    if (!ok) {
        /* the weights moved into Metal buffers stay valid for the CPU: only the path is off */
        fprintf(stderr, "[qwen38-metal] off: %s\n", why ? why : "out of GPU memory");
        return;
    }
    if (!q38m_experts_start(m)) return;
    const char *de = getenv("Q38_METAL_DECLINE_EVERY");
    g->decline_every = de && *de ? atoi(de) : 0;
    const char *pf = getenv("Q38_METAL_PROFILE");
    g->profile = pf && *pf == '1';
    const char *qc = getenv("Q38_METAL_QSA_CHECK");
    g->check = qc && *qc == '1';
    const char *kw = getenv("Q38_METAL_KV_WRAP");
    g->no_wrap = kw && *kw && !atoi(kw);
    g->on = 1;
    g->dn_where = Q38M_HOST; g->host_zero = 1;
    atexit(q38m_report);
    fprintf(stderr, "[qwen38-metal] graph ready on %s: %d layers, the final mixer and lm_head on the GPU, the routed "
                    "experts on the %s; %.2f GiB in Metal buffers (the weights shared with the CPU), %s kernels, "
                    "QSA's selection on the GPU past %d positions, in %.1fs (COLI_METAL=0: the CPU)\n",
            q36_gpu_device_name(), c->layers, g->experts_on ? "GPU (the CPU picks and loads them)" : "CPU",
            g->gpu_bytes / 1073741824.0, q36_gpu_is_exact() ? "exact" : "fast",
            c->idx_budget + c->idx_ratio - 1, now_s() - t0);
}

/* ---- state between the host and the GPU ------------------------------------------------- */
static size_t q38m_rec_n(const Cfg *c) { return (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim; }
static size_t q38m_conv_n(const Cfg *c) { return (size_t)c->dn_conv_dim * (c->dn_convk - 1); }
static size_t q38m_ple_n(const Cfg *c) { return (size_t)c->hc_width * (c->ple_convk - 1) * c->ngram_size; }

/* The host's DeltaNet and PLE state from the GPU's (every GPU step ends synced). */
static void q38m_sync_host(Model *m) {
    Q38Metal *g = &g_q38m;
    if (!g->on || g->dn_where != Q38M_DEV) return;
    Cfg *c = &m->c;
    q36_gpu_sync();
    for (int i = 0; i < c->layers; i++) {
        if (c->is_attn[i]) continue;
        memcpy(m->DN_rec[i], q36_tensor_data(g->L[i].state), q38m_rec_n(c) * sizeof(float));
        memcpy(m->DN_conv[i], q36_tensor_data(g->L[i].ring), q38m_conv_n(c) * sizeof(float));
    }
    if (m->PLE_conv_state) memcpy(m->PLE_conv_state, q36_tensor_data(g->pring), q38m_ple_n(c) * sizeof(float));
    g->dn_where = Q38M_BOTH;
}
/* The host rewrote its DeltaNet and PLE state (zero: with zeros): the GPU takes it up before its next step. */
static void q38m_host_wrote(Model *m, int zero) {
    (void)m;
    if (!g_q38m.on) return;
    g_q38m.dn_where = Q38M_HOST; g_q38m.host_zero = zero;
}
/* Rows from `len` on are stale on the GPU: its KV mirror's from there go up again, and the block
 * keys of the blocks they touch are made again. */
static void q38m_stale_from(Model *m, int len) {
    Q38Metal *g = &g_q38m;
    int nb = len / m->c.idx_ratio;
    for (int i = 0; i < m->c.layers; i++) {
        if (g->kv_valid[i] > len) g->kv_valid[i] = len;
        if (g->pk_valid[i] > nb) g->pk_valid[i] = nb;
    }
}
/* `len` positions stand (a rejected draft, a restore): the GPU's rows past them are stale. slot
 * >= 0: the host swapped in a verify's copy of its state (the verify ran on the CPU). */
static void q38m_rollback(Model *m, int slot, int len) {
    Q38Metal *g = &g_q38m;
    if (!g->on) return;
    q38m_stale_from(m, len);
    if (slot >= 0) g->dn_where = Q38M_HOST, g->host_zero = 0;
}
/* The CPU runs the step at pos_base: its state current first, the GPU's rows from pos_base on stale. */
static void q38m_cpu_step(Model *m, int pos_base) {
    Q38Metal *g = &g_q38m;
    if (!g->on) return;
    q38m_sync_host(m);
    g->dn_where = Q38M_HOST; g->host_zero = 0;
    q38m_stale_from(m, pos_base);
}

/* ---- the KV rows ------------------------------------------------------------------------ */
/* ensure_kv's allocator for the K, V and index-key rows in this build: page aligned and a whole
 * number of pages (16 KiB, a multiple of 4 KiB too), so the GPU can wrap them (q38m_kv_bind). */
#define Q38M_PAGE ((size_t)16384)
static size_t q38m_kv_bytes(int64_t n) { return ((size_t)n * sizeof(float) + Q38M_PAGE - 1) / Q38M_PAGE * Q38M_PAGE; }
static float *q38_kv_falloc(int64_t n) {
    if (n < 0 || (uint64_t)n > (SIZE_MAX - Q38M_PAGE) / sizeof(float)) { fprintf(stderr, "falloc: n=%lld is out of range\n", (long long)n); exit(1); }
    void *p = NULL;
    if (posix_memalign(&p, Q38M_PAGE, q38m_kv_bytes(n ? n : 1))) { fprintf(stderr, "OOM allocating %lld floats\n", (long long)n); exit(1); }
    return (float *)p;
}
static void q38m_kv_drop(Q38mLayer *L) {
    q36_tensor_free(L->kc); q36_tensor_free(L->vc); q36_tensor_free(L->ikc);
    q36_tensor_free(L->bk); q36_tensor_free(L->sc);
    L->kc = L->vc = L->ikc = L->bk = L->sc = NULL;
    L->hk = L->hv = L->hik = NULL; L->hcap = 0; L->wrapped = 0;
}
/* ensure_kv, before it frees the host's rows: the GPU's tensors of them go first. */
static void q38m_kv_release(Model *m) {
    Q38Metal *g = &g_q38m;
    if (!g->L) return;
    for (int i = 0; i < m->c.layers; i++) if (m->c.is_attn[i]) q38m_kv_drop(&g->L[i]);
}
/* ensure_kv, after it allocated the host's rows with q38_kv_falloc: the arrays the GPU may wrap. */
static void q38m_kv_new(Model *m) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    if (!g->own) g->own = (float **)calloc((size_t)3 * c->layers, sizeof(float *));
    if (!g->own) return;
    for (int i = 0; i < c->layers; i++) {
        g->own[3 * i] = m->K[i]; g->own[3 * i + 1] = m->V[i]; g->own[3 * i + 2] = m->IK[i];
    }
    g->own_cap = m->kv_cap;
}
/* Layer i's tensors for the host's rows as they are now (the host may have reallocated them): its
 * K, V and index keys wrapped where q38_kv_falloc made them, else mirrored (all of them stale), the
 * block keys and scores for its capacity. 0 when out of GPU memory. */
static int q38m_kv_bind(Model *m, int i) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i];
    if (L->kc && L->hk == m->K[i] && L->hv == m->V[i] && L->hik == m->IK[i] && L->hcap == m->kv_cap) return 1;
    q38m_kv_drop(L);
    int64_t cap = m->kv_cap, nkv = (int64_t)c->kv_heads * cap * c->head_dim, nik = cap * c->idx_dim;
    int64_t nb = cap / c->idx_ratio > 0 ? cap / c->idx_ratio : 1;
    if (!g->no_wrap && g->own && g->own_cap == m->kv_cap && g->own[3 * i] == m->K[i] && g->own[3 * i + 1] == m->V[i] &&
        g->own[3 * i + 2] == m->IK[i]) {
        L->kc = q36_tensor_wrap(m->K[i], q38m_kv_bytes(nkv));
        L->vc = q36_tensor_wrap(m->V[i], q38m_kv_bytes(nkv));
        L->ikc = q36_tensor_wrap(m->IK[i], q38m_kv_bytes(nik));
        L->wrapped = L->kc && L->vc && L->ikc;
    }
    if (!L->wrapped) {
        q36_tensor_free(L->kc); q36_tensor_free(L->vc); q36_tensor_free(L->ikc);
        L->kc = q36_tensor_new((size_t)nkv * 4); L->vc = q36_tensor_new((size_t)nkv * 4);
        L->ikc = q36_tensor_new((size_t)nik * 4);
    }
    L->bk = q36_tensor_new((size_t)nb * c->idx_dim * 4);
    L->sc = q36_tensor_new((size_t)nb * 4);
    g->kv_valid[i] = 0; g->pk_valid[i] = 0;
    if (!L->kc || !L->vc || !L->ikc || !L->bk || !L->sc) { q38m_kv_drop(L); return 0; }
    L->hk = m->K[i]; L->hv = m->V[i]; L->hik = m->IK[i]; L->hcap = m->kv_cap;
    return 1;
}
/* Every attention layer's tensors (q38m_kv_bind), and the blocks' angles up to `blocks`: the
 * (cos, sin) of q38_rope at each block's first position, as the host computes the row's. */
static int q38m_bind(Model *m, int blocks) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    g->kv_bytes[0] = g->kv_bytes[1] = 0;
    for (int i = 0; i < c->layers; i++) {
        if (!c->is_attn[i]) continue;
        if (!q38m_kv_bind(m, i)) return 0;
        Q38mLayer *L = &g->L[i];
        g->kv_bytes[!L->wrapped] += (double)q36_tensor_bytes(L->kc) + q36_tensor_bytes(L->vc) + q36_tensor_bytes(L->ikc);
    }
    int half = c->rotary_dim / 2, R = c->idx_ratio;
    if (!half || blocks <= g->rotb_n) return 1;
    if (blocks > g->rotb_cap) {
        int cap = m->kv_cap / R > blocks ? m->kv_cap / R : blocks;
        q36_tensor *t = q36_tensor_new((size_t)cap * 2 * half * 4);
        if (!t) return 0;
        if (g->rotb) memcpy(q36_tensor_data(t), q36_tensor_data(g->rotb), (size_t)g->rotb_n * 2 * half * 4);
        q36_tensor_free(g->rotb);
        g->rotb = t; g->rotb_cap = cap;
    }
    float *rb = q36_tensor_data(g->rotb);
    for (int b = g->rotb_n; b < blocks; b++)
        for (int k = 0; k < half; k++) {
            float ang = (float)(b * R) / powf(c->theta, (float)(2 * k) / c->rotary_dim);
            rb[((size_t)b * half + k) * 2] = cosf(ang); rb[((size_t)b * half + k) * 2 + 1] = sinf(ang);
        }
    g->rotb_n = blocks;
    return 1;
}

/* Before a GPU step at pos: the host's state up if it is newer, the KV rows a mirror lacks. */
static void q38m_push(Model *m, int pos) {
    Q38Metal *g = &g_q38m;
    Cfg *c = &m->c;
    int D = c->head_dim, ID = c->idx_dim;
    if (g->dn_where == Q38M_HOST) {
        for (int i = 0; i < c->layers; i++) {
            if (c->is_attn[i]) continue;
            float *s = q36_tensor_data(g->L[i].state), *r = q36_tensor_data(g->L[i].ring);
            if (g->host_zero) { memset(s, 0, q38m_rec_n(c) * 4); memset(r, 0, q38m_conv_n(c) * 4); }
            else { memcpy(s, m->DN_rec[i], q38m_rec_n(c) * 4); memcpy(r, m->DN_conv[i], q38m_conv_n(c) * 4); }
        }
        float *pr = q36_tensor_data(g->pring);
        if (g->host_zero || !m->PLE_conv_state) memset(pr, 0, q38m_ple_n(c) * 4);
        else memcpy(pr, m->PLE_conv_state, q38m_ple_n(c) * 4);
        g->dn_where = Q38M_BOTH;
    }
    for (int i = 0; i < c->layers; i++) {
        if (!c->is_attn[i] || g->kv_valid[i] >= pos) continue;
        Q38mLayer *L = &g->L[i];
        if (!L->wrapped) {
            int t0 = g->kv_valid[i], n = pos - t0;
            size_t cap = (size_t)m->kv_cap;
            float *kc = q36_tensor_data(L->kc), *vc = q36_tensor_data(L->vc), *ikc = q36_tensor_data(L->ikc);
            for (int h = 0; h < c->kv_heads; h++) {
                memcpy(kc + ((size_t)h * cap + t0) * D, m->K[i] + ((size_t)h * cap + t0) * D, (size_t)n * D * 4);
                memcpy(vc + ((size_t)h * cap + t0) * D, m->V[i] + ((size_t)h * cap + t0) * D, (size_t)n * D * 4);
            }
            memcpy(ikc + (size_t)t0 * ID, m->IK[i] + (size_t)t0 * ID, (size_t)n * ID * 4);
        }
        g->kv_valid[i] = pos;
    }
}

/* Q38_METAL_QSA_CHECK=1, after a step whose layer i selected blocks at pos: q38_attention's phases
 * A and B on the host, with the CPU's code, from the GPU's indexer rows (ip) and the host's index
 * keys, against what the GPU made: the index queries, the block keys and scores (bits) and the
 * selection (the set of blocks). */
static void q38m_qsa_check(Model *m, int i, int pos) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i]; Layer *l = &m->L[i];
    int IQ = c->idx_qheads, ID = c->idx_dim, R = c->idx_ratio, nb = (pos + 1) / R, take = c->idx_budget / R;
    const float *ip = q36_tensor_data(L->ip), *giq = q36_tensor_data(L->iq), *gpk = q36_tensor_data(L->bk);
    const float *gsc = q36_tensor_data(L->sc);
    const int *gsel = q36_tensor_data(L->sel);
    float *q = falloc((int64_t)IQ * ID), *pool = falloc(ID);
    Q38Block *rk = (Q38Block *)malloc((size_t)nb * sizeof(Q38Block));
    unsigned char *mine = (unsigned char *)calloc((size_t)nb, 1);
    if (!rk || !mine) { fprintf(stderr, "OOM QSA check\n"); exit(1); }
    int qdiff = 0;
    for (int h = 0; h < IQ; h++) {
        float *qh = q + (size_t)h * ID;
        memcpy(qh, ip + (size_t)h * ID, (size_t)ID * 4);
        q38_rms0(qh, qh, l->idx_qn, ID, c->eps); q38_rope_pos(m, qh, ID, c->rotary_dim, pos, c->theta);
    }
    if (memcmp(q, giq, (size_t)IQ * ID * 4)) qdiff = 1;
    const float *IKl = m->IK[i];
    for (int b = 0; b < nb; b++) {
        memset(pool, 0, (size_t)ID * 4);
        for (int r = 0; r < R; r++) { const float *raw = IKl + (int64_t)(b * R + r) * ID; for (int d = 0; d < ID; d++) pool[d] += raw[d] / R; }
        q38_rms0(pool, pool, l->idx_kn, ID, c->eps); q38_rope_pos(m, pool, ID, c->rotary_dim, b * R, c->theta);
        if (memcmp(pool, gpk + (size_t)b * ID, (size_t)ID * 4)) g->check_keys++;
        float score = 0.f;
        for (int h = 0; h < IQ; h++) { float a = q38_dot8(q + (int64_t)h * ID, pool, ID); if (a > 0.f) score += a; }
        rk[b] = (Q38Block){score / sqrtf((float)ID), b};
        if (memcmp(&rk[b].score, gsc + b, 4)) g->check_scores++;
    }
    g->check_keys_n += (unsigned long long)nb; g->check_scores_n += (unsigned long long)nb;
    qsort(rk, (size_t)nb, sizeof(Q38Block), q38_block_desc);
    if (take < nb && rk[take - 1].score == rk[take].score) g->check_ties++;   /* the rule decides */
    for (int z = 0; z < take; z++) mine[rk[z].block] = 1;
    int differ = 0;
    for (int z = 0; z < take; z++) {
        int p0 = gsel[z * R], b = p0 / R;
        if (p0 % R || b >= nb || !mine[b]) differ = 1;
        else mine[b] = 0;   /* each block once */
    }
    for (int t = nb * R; t <= pos; t++) if (gsel[take * R + t - nb * R] != t) differ = 1;
    g->check_layers++; g->check_sel += differ; g->check_queries += qdiff;
    free(q); free(pool); free(rk); free(mine);
}

/* The n-gram rows of one token as q38_ple reads them, the history moved on (q38c_ple_rows). */
static void q38m_ple_rows(Model *m, int id, float *e) {
    Cfg *c = &m->c; int E = c->ngram_heads * c->ngram_head_dim;
    int64_t *hist = m->ple_history; int *hlen = &m->ple_history_len;
    int64_t p1 = *hlen >= 1 ? hist[*hlen - 1] : c->eos_id;
    int64_t p2 = *hlen >= 2 ? hist[*hlen - 2] : c->eos_id;
    if (m->ple_pref && m->ple_pref_rows >= 1) memcpy(e, m->ple_pref, (size_t)E * sizeof(float));
    else for (int h = 0; h < c->ngram_heads; h++) {
        int ng = h < c->heads_per_ngram ? 2 : 3;
        q38_ple_row(m, q38_hash_row(m, h, ng, id, p1, p2), e + (int64_t)h * c->ngram_head_dim);
    }
    if (id == c->eos_id) *hlen = 0;
    else if (*hlen == 0) { hist[0] = id; *hlen = 1; }
    else if (*hlen == 1) { hist[1] = id; *hlen = 2; }
    else { hist[0] = hist[1]; hist[1] = id; }
}

/* ---- one decode step ------------------------------------------------------------------- */
/* q38_gr_read: mixed (and with inj the inject weights) from the streams */
static int q38m_gr_read(Model *m, const Q38mGr *r, q36_tensor *inj) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int H = c->hidden, C = c->hc_count, R = c->hc_rank;
    int ok = q38k_rmsnorm(g->hn, g->hyper, r->norm, C, H, H, H, H, 0, c->eps) && q38m_mm(g->low, g->hn, &r->down) &&
             q38k_ew(g->low, g->low, NULL, R, 0, (float)C) && q38m_mm(g->mix, g->low, &r->up) &&
             q38k_hc_mix(g->mixed, g->mix, g->hn, C, H);
    if (ok && inj) ok = q38m_mm(inj, g->hn, &r->inject) && q38k_ew(inj, inj, NULL, C, 1, (float)C);
    return ok;
}

/* The MoE's output (pending: 1 the CPU's routed sum in g->routed, 2 the GPU's experts in g->ey) plus the
 * gated shared expert, applied to the streams */
static int q38m_moe_apply(Model *m, int pending) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    if (pending == 2)
        return q38k_hc_apply_moe(g->hyper, g->injm, g->ey, g->ew, c->topk, g->ds, g->sgd, c->hc_count, c->hidden);
    return q38k_hc_apply(g->hyper, g->injm, g->routed, g->ds, g->sgd, c->hc_count, c->hidden);
}

/* The step of token ids[0] at pos_base on the GPU: 1 done (logits in logit, the final streams in
 * hyper_h with want_streams), 0 declined with nothing changed. hyper_h holds the embedding's
 * streams on entry. */
static int q38m_forward(Model *m, const int *ids, int S, int pos_base, int nlogits, float *hyper_h,
                        int want_streams, float *logit) {
    Q38Metal *g = &g_q38m;
    if (!g->on) return 0;
    Cfg *c = &m->c;
    /* the row's attention: every row 0 .. pos while it sees every block, else QSA's selection of
     * take blocks and the tail (q38_attention's take, selected and visible) */
    int R = c->idx_ratio, visible = pos_base + 1, blocks = visible / R, take = c->idx_budget / R;
    int qsa = blocks > take, rows = qsa ? take * R + visible - blocks * R : visible;
    int decline = S != 1 || nlogits != 1 || g->failed || pos_base + 1 > m->kv_cap || rows > Q38_ATTN_ROWS ||
                  m->mux_rows || m->mpos || m->vis_map || m->snap_rows > 0;
    if (!decline && g->decline_every > 0 && ++g->decode_asked % (unsigned)g->decline_every == 0) decline = 1;
    if (!decline && !q38m_bind(m, blocks)) {
        fprintf(stderr, "[qwen38-metal] out of GPU memory for the KV rows at position %d: the CPU runs the step\n", pos_base);
        decline = 1;
    }
    if (decline) { g->declined++; return 0; }
    int H = c->hidden, W = c->hc_width, C = c->hc_count, pos = pos_base, half = c->rotary_dim / 2;
    int QH = c->q_heads, KVH = c->kv_heads, D = c->head_dim, SI = c->shared_inter, ID = c->idx_dim;
    int IQ = c->idx_qheads, cap = m->kv_cap;
    double t0 = now_s();
    q38m_push(m, pos);
    memcpy(q36_tensor_data(g->hyper), hyper_h, (size_t)W * sizeof(float));
    if (half) {   /* q38_rope's angles: theta^(2i / rotary_dim), the same powf, cosf and sinf */
        float *rot = q36_tensor_data(g->rot);
        for (int i = 0; i < half; i++) {
            float ang = (float)pos / powf(c->theta, (float)(2 * i) / c->rotary_dim);
            rot[2 * i] = cosf(ang); rot[2 * i + 1] = sinf(ang);
        }
    }
    if (c->ple_layer >= 0) q38m_ple_rows(m, ids[0], q36_tensor_data(g->emb));
    /* no q36_gpu_keepalive: measured on an M1 Max, its dispatches beside these batches took the GPU's own
     * time of a step from 24 to 42 ms */
    int ok = 1, pending = 0;   /* the last layer's routed experts: 1 in g->routed (the CPU's), 2 in g->ey (the GPU's) */
    for (int i = 0; i < c->layers && ok; i++) {
        Layer *l = &m->L[i]; Q38mLayer *L = &g->L[i];
        if (pending) ok = q38m_moe_apply(m, pending);
        if (ok && i == c->ple_layer)
            ok = q38m_mm(g->keys, g->emb, &L->pk) && q38m_mm(g->val, g->emb, &L->pv) &&
                 q38k_ple_gate(g->gated, g->normv, g->pkn, g->pqn, g->keys, g->hyper, g->val, L->pnk, L->pnq, L->pncv,
                               C, H, c->eps) &&
                 q38k_ple_conv(g->hyper, g->pring, g->gated, g->normv, L->pconv, W, c->ple_convk, c->ngram_size);
        ok = ok && q38m_gr_read(m, &L->ag, g->inja);
        if (ok && c->is_attn[i]) {
            ok = q38m_mm(g->q, g->mixed, &L->q) && q38m_mm(g->k, g->mixed, &L->k) && q38m_mm(g->v, g->mixed, &L->v) &&
                 q38m_mm(L->ip, g->mixed, &L->ik) &&
                 q38k_idx_prep(L->iq, L->ikc, L->ip, L->iqn, g->rot, IQ, ID, half, pos, cap, !qsa, c->eps);
            if (ok && qsa) {   /* the blocks this step completed (or all, after the CPU's steps), scored, the best kept */
                int made = g->pk_valid[i];
                ok = (made >= blocks ||
                      q38k_qsa_pool(L->bk, L->ikc, L->ikn, g->rotb, ID, half, R, made, blocks - made, c->eps)) &&
                     q38k_qsa_score(L->sc, L->iq, L->bk, IQ, ID, blocks, sqrtf((float)ID)) &&
                     q38k_qsa_select(L->sel, L->sc, blocks, take, R, pos);
                g->pk_valid[i] = blocks;
                g->qsa_layers++;
            }
            ok = ok &&
                 q38k_attn_prep(g->qo, L->kc, L->vc, g->q, g->k, g->v, L->qn, L->kn, g->rot, QH, KVH, D, half, pos,
                                cap, q38_kv16(), c->eps) &&
                 q38k_attn_decode(g->heads, g->qo, g->q, L->kc, L->vc, qsa ? L->sel : NULL, g->att_sc, g->att_part, QH,
                                  KVH, D, rows, cap) &&
                 q38m_mm(g->blk, g->heads, &L->o);
        } else if (ok)
            ok = q38m_mm(g->qkv, g->mixed, &L->qkv) && q38m_mm(g->z, g->mixed, &L->z) &&
                 q38m_mm(L->ab_b, g->mixed, &L->b) && q38m_mm(L->ab_a, g->mixed, &L->a) &&
                 q38k_dn_conv(g->convo, L->ring, g->qkv, L->conv, c->dn_conv_dim, c->dn_convk) &&
                 q38k_dn_rec(g->dny, L->state, g->convo, g->ab, g->z, L->alog, L->dt, L->norm, c->dn_vheads,
                             c->dn_kheads, c->dn_kdim, c->dn_vdim, g_q38_dn_tiled, g_q38_a_direct, c->eps) &&
                 q38m_mm(g->blk, g->dny, &L->out);
        ok = ok && q38k_hc_apply(g->hyper, g->inja, g->blk, NULL, NULL, C, H) && q38m_gr_read(m, &L->mg, g->injm) &&
             q38m_mm(g->lg, g->mixed, &L->router);
        if (ok && g->profile) ok = q36_gpu_flush_timed(&g->gpu_ms);
        int mark = ok ? q36_gpu_mark() : 0;   /* the GPU runs up to the router's logits */
        /* the shared expert and its gate while the CPU computes the routed experts */
        ok = mark && q38m_mm(g->sgv, g->mixed, &L->sg) && q38m_mm(g->suv, g->mixed, &L->su) &&
             q38k_ew(g->shv, g->sgv, g->suv, SI, 2, 1.f) && q38m_mm(g->ds, g->shv, &L->sd) &&
             q38m_mm(g->sgd, g->mixed, &L->sgate) && (g->profile ? q36_gpu_flush_timed(&g->gpu_ms) : q36_gpu_flush());
        double tw = now_s();
        ok = ok && q36_gpu_wait_mark(mark);
        double tm = now_s();
        g->t_wait += tm - tw;
        if (!ok) break;
        int on_gpu = g->experts_on ? q38m_experts(m, i) : 0;
        if (on_gpu < 0) { ok = 0; break; }
        if (on_gpu) {
            g->moe_gpu++;
            pending = 2;
        } else {
            q38_moe_ex(m, l, i, (const float *)q36_tensor_data(g->mixed), 1, g->host_routed,
                       (const float *)q36_tensor_data(g->lg), 1);
            memcpy(q36_tensor_data(g->routed), g->host_routed, (size_t)H * sizeof(float));
            if (g->experts_on) g->moe_cpu++;
            pending = 1;
        }
        g->t_moe += now_s() - tm;
    }
    ok = ok && q38m_moe_apply(m, pending) && q38m_gr_read(m, &g->fg, NULL) && q38m_mm(g->logits, g->mixed, &g->head);
    if (ok && g->profile) ok = q36_gpu_flush_timed(&g->gpu_ms);
    double tw = now_s();
    ok = q36_gpu_sync() && ok;
    g->t_wait += now_s() - tw;
    if (!ok) {
        /* a kernel refused or the GPU failed partway: the state is neither the host's nor whole.
         * Nothing here can be replayed, so the run stops rather than continue from a wrong state. */
        fprintf(stderr, "[qwen38-metal] the GPU step at position %d failed; stopping (COLI_METAL=0 runs the CPU)\n", pos);
        exit(1);
    }
    memcpy(logit, q36_tensor_data(g->logits), (size_t)c->vocab * sizeof(float));
    if (want_streams) memcpy(hyper_h, q36_tensor_data(g->hyper), (size_t)W * sizeof(float));
    /* a mirror's row to the host's K, V and index keys (wrapped: the GPU wrote the host's): the CPU's
     * attention reads them on its next steps */
    for (int i = 0; i < c->layers; i++) {
        if (!c->is_attn[i]) continue;
        Q38mLayer *L = &g->L[i];
        if (!L->wrapped) {
            const float *kc = q36_tensor_data(L->kc), *vc = q36_tensor_data(L->vc);
            for (int h = 0; h < KVH; h++) {
                memcpy(m->K[i] + ((size_t)h * cap + pos) * D, kc + ((size_t)h * cap + pos) * D, (size_t)D * 4);
                memcpy(m->V[i] + ((size_t)h * cap + pos) * D, vc + ((size_t)h * cap + pos) * D, (size_t)D * 4);
            }
            memcpy(m->IK[i] + (size_t)pos * ID, (const float *)q36_tensor_data(L->ikc) + (size_t)pos * ID, (size_t)ID * 4);
        }
        g->kv_valid[i] = pos + 1;
        if (qsa && g->check) q38m_qsa_check(m, i, pos);
    }
    g->dn_where = Q38M_DEV; g->host_zero = 0;
    g->steps++;
    g->t_step += now_s() - t0;
    if (g->profile) {
        if (g->step_n == g->step_cap) {
            int cap = g->step_cap ? 2 * g->step_cap : 256;
            float *t = (float *)realloc(g->step_ms, (size_t)cap * sizeof(float));
            if (t) g->step_ms = t, g->step_cap = cap;
        }
        if (g->step_n < g->step_cap) g->step_ms[g->step_n++] = (float)(1e3 * (now_s() - t0));
    }
    return 1;
}
#endif
