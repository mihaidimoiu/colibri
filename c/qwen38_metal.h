/* qwen38_metal.h -- Qwen3.8 / Qwen4's forwards on a Mac's GPU (Metal), phase 6: decode steps,
 * prompts (layer by layer) and verifies; decode steps and verifies ahead of their routers
 * (q38m_ahead_start's note); the MTP head's passes (q38m_mtp_rows).
 *
 * Included by qwen38_core.h in a `make qwen38 METAL=1` build (QWEN38_METAL_GRAPH). It reuses the
 * qwen36 engine's Metal library (qwen36_gpu.h, qwen36_metal.m, metal/qwen36.metal) unchanged, and
 * adds the q38_ kernels there (the hyper-connections, DeltaNet, attention and PLE of `rows` rows,
 * each keeping the arithmetic of the qwen38_core.h function it names; a row's bits do not depend on
 * the others, so a decode step is the one-row case).
 *
 * What runs where, per forward of S rows (a decode step S = 1, a verify S = k + 1 <= 8, a prompt
 * more; q38m_forward cuts a prompt into segments of Q38_METAL_PROMPT_ROWS rows, q38m_rows runs one;
 * a prompt of several segments runs layer by layer over chunks of Q38_METAL_LAYER_ROWS rows,
 * q38m_rows_lm: each layer's experts found once a chunk):
 *   host: the tokens' embeddings (the four streams), the RoPE angles of the positions, the PLE's
 *         n-gram rows (q38m_ple_rows, as the Vulkan chain's q38c_ple_rows), and at every layer
 *         the routing of every row: the softmax and top-k of the router's logits (q38_route_row,
 *         the CPU's own), and the chosen experts in the expert cache (q38_expert_get_batch: a
 *         miss is read from the GGUF as on the CPU);
 *   GPU:  every layer's HC reads and applies, the PLE gate and convolution, DeltaNet (its state
 *         and convolution rings stay on the GPU; the rows in order), the attention with QSA's
 *         selection (below), the router's logits, the shared expert and its gate, the routed
 *         experts (q36_expert_gate_up_gq and q36_expert_down_gq on the cache's slots, grouped
 *         by expert, their gated sum in the HC apply), the final HC read and lm_head of the
 *         rows the engine asks logits of (nlogits, the last).
 *   One wait a layer: the GPU stops after the router's logits; while the CPU picks and loads the
 *   experts the GPU computes the shared expert; the routed experts are encoded with the next
 *   layer, which starts with the combination. A segment's rows route to most of a layer's
 *   experts: q38m_experts loads them all at once where the layer's cache holds them (the cached
 *   ones' products encoded first, running while the misses are read), else in groups of half the
 *   cache, the cached ones first, the GPU done with a group's slots before the group after the
 *   next one can take them. A forward of Q38_METAL_ROUTE_ROWS rows or more (a prompt's segment)
 *   is routed on the GPU (q38_route, the CPU's bits) and the CPU reads the choices.
 *   Ahead of the routers (decode steps and verifies, every expert cached; any cache with
 *   Q38_METAL_AHEAD=1): no wait but at an expert not cached (q38m_ahead_window, q38m_pipe).
 * The expert cache is the CPU engine's (a cache per layer, its LRU and its loader), its slots cut
 * from the Metal heaps the qwen36 graph's cache uses (q38m_slot_storage): the file's blocks, read
 * once, by the CPU's code and the GPU's kernels alike. Q38_METAL_EXPERTS=0 (or a model or cache the
 * kernels do not take) leaves the routed experts to the CPU as in phase 1 (q38_moe_ex,
 * routed_only = 1).
 * A verify (m->snap_rows = k > 0, prompt lookup's or the MTP head's drafts): the DeltaNet and PLE
 * state after each of its first k rows is copied on the GPU (the convolutions and the recurrence
 * run a row a dispatch for those rows, the copy written by the same dispatch), the n-gram history
 * on the host, as q38_deltanet and q38_ple copy them; a rejected draft swaps the copy in
 * (q38m_rollback), as the Vulkan chain's q38c_rollback. Its rows get a decode step's bits: every
 * matrix of 8 rows or fewer runs the one-row kernels' arithmetic, and the attention sums its
 * values in Q38_ATTN_CHUNK rows as a decode step does.
 * The MTP head's passes (its layer at index c.layers; the arrays by layer have a row more) run here too,
 * q38m_mtp_rows (below), from the streams the model's forward returned; its KV rows are the host's.
 * Declined (0: the CPU runs the forward, the GPU's state synced back first): several
 * conversations (KV_SLOTS), pictures, the echo's read-out (every row's logits), rows past the
 * host's KV rows, Q38_METAL_PROMPT=0's prompts, Q38_METAL_VERIFY=0's verifies, and
 * Q38_METAL_DECLINE_EVERY's decode steps (a test of the hand-off). The host is the truth after a
 * CPU forward: the next GPU forward uploads the DeltaNet and PLE state and the KV rows it lacks.
 *
 * The attention (q38_attention): a row at pos sees every block while pos + 1 < budget + R (blocks
 * <= budget / R) and attends to rows 0 .. pos (q38k_attn in position order). Past that, QSA's
 * selection on the GPU: the index keys of the rows go into the index-key cache (q38k_idx_prep,
 * with the index queries normed and turned); every complete block's key (the mean of its R index
 * keys, normed, turned at its first position) is made once, when a forward completes the block,
 * and kept (bk, pk_valid[i] blocks made: q38k_qsa_pool); each row's blocks' scores (q38k_qsa_score:
 * the CPU's q38_dot8, its ReLU sum and its division, in its order, so its bits), its budget / R
 * best blocks by q38_block_desc's rule, equal scores the lower block (q38k_qsa_select: a radix
 * select), their positions and the tail's listed for q38k_attn. A prompt's rows go through the
 * scores, the selection and the attention Q38M_ATT_ROWS at a time (their scratch).
 * Q38_METAL_QSA_CHECK=1 recomputes every row's selection on the host with the CPU's code from the
 * GPU's index rows and counts what differs (the exit line).
 *
 * The KV rows: ensure_kv allocates the host's K, V and index-key rows page aligned in this build
 * (q38_kv_falloc) and the GPU wraps them (q36_tensor_wrap): one copy, written by whichever runs the
 * forward, as large as the context the engine was started with. Rows the host allocated otherwise
 * are mirrored in Metal buffers of the same shape instead, kv_valid[i] saying how many of layer i's
 * rows the GPU holds as the host does: the host's are written at the end of every GPU forward, the
 * GPU's uploaded before one.
 *
 * State between the two: dn_where says where the newest DeltaNet/PLE state is (as the Vulkan
 * chain's), kv_valid[i] the KV rows (above), pk_valid[i] the block keys made from rows the host
 * still holds, snap_valid the verify copies the GPU holds. The weights the GPU reads are the
 * host's own bytes moved into Metal buffers once (q38m_adopt): no second copy, and the CPU keeps
 * using them. The rows' buffers are sized for a verify (Q38_SPEC_ROWS) and grow to a prompt's
 * segment for the prompt only. */
#ifndef QWEN38_METAL_H
#define QWEN38_METAL_H
#include "qwen36_gpu.h"

enum { Q38M_HOST = 0, Q38M_BOTH = 1, Q38M_DEV = 2 };
enum { Q38M_GQ = 1, Q38M_F32, Q38M_I8 };
/* a prompt's rows a segment (Q38_METAL_PROMPT_ROWS), and the rows its attention runs at once */
#define Q38M_PROMPT_ROWS 1024
#define Q38M_ATT_ROWS 32
/* a prompt's rows layer by layer at most (Q38_METAL_LAYER_ROWS; 0: segment by segment), q38m_rows_lm */
#define Q38M_LAYER_ROWS 4096
/* a prompt's attention sums its values in chunks of this many rows (a decode step's and a
 * verify's: Q38_ATTN_CHUNK); Q38M_ATT_ROWS x Q38_ATTN_ROWS / Q38M_ATT_CHUNK chunks of scratch is
 * Q38_SPEC_ROWS x Q38_ATTN_ROWS / Q38_ATTN_CHUNK, a verify's */
#define Q38M_ATT_CHUNK 64
/* a matrix as the GPU reads it: a GGUF's blocks (type), floats, or int8 rows with a scale each */
typedef struct { q36_tensor *t, *sc; int kind, type, in, out; } Q38mW;
typedef struct { q36_tensor *norm; Q38mW down, up, inject; } Q38mGr;
typedef struct {
    Q38mGr ag, mg;
    Q38mW q, k, v, o, ik;                     /* attention; ik: the indexer's key rows of idx_qk */
    q36_tensor *qn, *kn, *iqn, *ikn;          /* norms: query, key, index query, index key */
    /* the KV rows ([kv][cap][dim]) and the index keys ([cap][idx_dim]): the host's wrapped, or a
     * mirror (wrapped 0); hk, hv, hik and hcap: the host's arrays they stand for; bk: QSA's block
     * keys [cap / R][idx_dim] */
    q36_tensor *kc, *vc, *ikc, *bk;
    const float *hk, *hv, *hik;
    int hcap, wrapped;
    Q38mW qkv, z, b, a, out;                   /* DeltaNet */
    q36_tensor *conv, *alog, *dt, *norm, *state, *ring;
    q36_tensor *snap_state[Q38_SPEC_SNAPS], *snap_ring[Q38_SPEC_SNAPS];   /* a verify's copies */
    Q38mW router, sg, su, sd, sgate;           /* the MoE's dense part; sgate: the shared gate, 1 x H */
    Q38mW pk, pv;                              /* the PLE layer's projections */
    q36_tensor *pnk, *pnq, *pncv, *pconv;
} Q38mLayer;

typedef struct {
    int on, failed;
    int dn_where, host_zero, snap_valid;       /* snap_valid: the verify copies the GPU holds (rows) */
    int *kv_valid, *pk_valid;
    q36_tensor *rotb;                          /* (cos, sin) of every block's first position */
    int rotb_n, rotb_cap;                      /* blocks of rotb filled, its capacity */
    float **own;                               /* [3 layers]: the K, V, IK rows q38_kv_falloc made */
    int own_cap;                               /* their rows a layer */
    unsigned long long qsa_layers, qsa_prompt, check_layers, check_sel, check_scores, check_scores_n, check_keys,
                       check_keys_n, check_queries, check_ties;   /* rows x layers with QSA's selection; Q38_METAL_QSA_CHECK */
    int check, no_wrap;                        /* Q38_METAL_QSA_CHECK=1; Q38_METAL_KV_WRAP=0: mirrors */
    int in_prompt;                             /* the forward running is a prompt's */
    int prompts, verifies, seg_rows;           /* Q38_METAL_PROMPT, Q38_METAL_VERIFY, Q38_METAL_PROMPT_ROWS */
    double kv_bytes[2];                        /* the KV rows bound last: wrapped, mirrored */
    Q38mLayer *L;
    Q38mGr fg;
    Q38mW head;
    /* the rows' buffers (q38m_rows_reserve): the segment's scratch rows_cap rows each; those a layer's
     * segments share in a prompt run layer by layer (q38m_rows_lm: the streams hrows_cap, the rest prows_cap) */
    int rows_cap, prows_cap, hrows_cap;
    int lm_rows;                               /* Q38_METAL_LAYER_ROWS: the most rows a prompt runs layer by layer */
    float *hyper_own;                          /* the host's streams of a prompt, page aligned (q38m_hyper_alloc) */
    size_t hyper_own_n;
    unsigned long long lm_chunks, lm_segments, lm_wrapped;
    q36_tensor *hyper, *hn, *low, *mix, *mixed, *inja, *injm, *blk, *q, *k, *v, *qo, *heads, *ip, *iq;
    q36_tensor *qkv, *z, *dnb, *dna, *convo, *dny, *lg, *sgv, *suv, *shv, *ds, *sgd, *routed;
    q36_tensor *emb, *keys, *val, *gated, *normv, *pkn, *pqn, *rot;
    q36_tensor *pairs, *eh, *ey, *ew, *rids;   /* the routed experts on the GPU: choices, gate-up's, down's, gates; the GPU's choices */
    int route_rows;                            /* Q38_METAL_ROUTE_ROWS: forwards of more rows route on the GPU (0: never) */
    double t_route;                            /* the CPU's routing in q38m_experts */
    float *host_routed, *lgh, *egate;          /* the CPU's routed sum; the router's logits and the gates, on the host */
    int *eidx, *ework;                         /* the choices (rows x K); the counts, order and places of E experts */
    void **eslot;                              /* their slots (E) */
    q36_tensor *logits, *pring, *snap_pring[Q38_SPEC_SNAPS];
    /* the attention's scratch: the scores and the chunks' sums of Q38M_ATT_ROWS rows; QSA's blocks'
     * scores (qsc_stride a row) and lists (sel_stride) of as many */
    q36_tensor *att_sc, *att_part, *qsc, *sel;
    int qsc_stride, sel_stride;
    int experts_on;
    q36_gq_experts *et;                        /* the three types of every layer */
    size_t expert_bytes;                       /* the slots cut from the Metal heaps */
    unsigned long long moe_gpu, moe_cpu, moe_groups;   /* layers whose routed experts ran on the GPU, on the CPU; loads in groups */
    int decline_every;                         /* Q38_METAL_DECLINE_EVERY */
    unsigned long long steps, declined, decode_asked, verify_n, prompt_n, prompt_rows, segments;
    double t_step, t_wait, t_moe, gpu_ms;      /* decode steps: their time, waiting on the GPU, the CPU's experts */
    double t_prompt, t_pwait, t_pmoe;          /* prompts: the same */
    int profile;                               /* Q38_METAL_PROFILE */
    double gpu_bytes;
    float *step_ms;                            /* QWEN38_METAL_PROFILE: every GPU step's time */
    int step_n, step_cap;
    /* Q38_METAL_AHEAD: decode steps and verifies ahead of their routers (q38m_ahead_window) */
    int ahead, ahead_window;                   /* on; a window's layers (0: by the layers' misses) */
    q36_tensor *tab, *present, *factors;       /* the slot table: every layer's experts' slots by address */
    q36_tensor *aids, *agates, **aidv, **agv;  /* the routers' choices and gates, by layer (views) */
    uint64_t **slot_addr;                      /* each layer's slots' GPU addresses (0: not asked yet) */
    float *miss_avg;                           /* how often each layer stopped a step lately */
    int *pk_save;                              /* a window's block keys made, put back past a miss */
    unsigned long long *qsa_save;              /* and its QSA counts (layer rows, prompts' rows) */
    unsigned long long ahead_fw, ahead_windows, ahead_stops, ahead_layers;
    unsigned long long exp_bad;                /* the start's sample: the GPU's expf against the host's */
    /* the pipelined steps (q38m_pipe): each layer's experts guessed early and read ahead */
    int pipe, guess_k;                         /* a short cache: 0 waits, 1 pipelined (Q38_METAL_AHEAD=1), 2 windows
                                                * (Q38_METAL_AHEAD_WINDOW); the experts a row's guess names */
    q36_tensor *gmixed, *glg, *gids, **gidv;   /* the guess's MoE read, logits and ids (by layer) */
    uint8_t *pf, *pf_prot;                     /* layers x E: read ahead and not routed to since; a cache's protected slots */
    int *pmark;                                /* a step's marks, by layer */
    int *pk_at;                                /* the block keys made before each layer's trunk was encoded */
    unsigned long long *qsa_at;                /* and the QSA counts */
    unsigned long long pipe_fw, pf_loads, pf_used, pf_skipped;
    double t_pf, t_gwait, t_penc, t_pstop, t_pend; /* the reads ahead; the waits for the guesses; encoding; stops; the last wait */
    /* the MTP head (q38m_mtp_rows): its layer is L[c.layers] (the arrays by layer have a row more); its input
     * (fc_embedding, fc_hidden and their norms) and its mixer; ones: a row's inject weights of 1 a stream */
    int mtp_on, mtp_cpu_experts;
    Q38mW mfe, mfh;
    q36_tensor *mne, *mnh, *ones;
    Q38mGr mmix;
    unsigned long long mtp_passes, mtp_rows, mtp_drafts, mtp_host, mtp_moe_gpu, mtp_moe_cpu, mtp_qsa;
    double t_mtp, t_mtp_wait, t_mtp_moe;
} Q38Metal;
static Q38Metal g_q38m;

/* layer i attends (the MTP head's, index c.layers, does) */
static int q38m_attn(const Cfg *c, int i) { return i >= c->layers || c->is_attn[i]; }
/* the layers the GPU keeps rows of: the model's and, with the MTP head attached, the head's */
static int q38m_nl(const Model *m) { return m->c.layers + (m->mtp ? 1 : 0); }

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

/* y = w x, `rows` rows */
static int q38m_mm(q36_tensor *y, q36_tensor *x, const Q38mW *w, int rows) {
    if (w->kind == Q38M_GQ) return q36_dot_gq(y, x, w->t, w->type, 1.f, rows, w->in, w->out);
    if (w->kind == Q38M_F32) return q38k_dot_f32(y, x, w->t, rows, w->in, w->out);
    if (w->kind == Q38M_I8) return q36_dot_i8(y, x, w->t, w->sc, rows, w->in, w->out);
    return 0;
}

static void q38m_report(void) {
    Q38Metal *g = &g_q38m;
    if (!g->on && !g->steps && !g->declined) return;
    unsigned long long dec = g->steps - g->verify_n - g->prompt_n;
    fprintf(stderr, "[qwen38-metal] forwards on the GPU: %llu (declined: %llu): %llu decode steps, %llu verifies, %llu "
                    "prompts (%llu rows in %llu segments)\n",
            g->steps, g->declined, dec, g->verify_n, g->prompt_n, g->prompt_rows, g->segments);
    if (dec)
        fprintf(stderr, "[qwen38-metal] a GPU decode step: %.1f ms, of which %.1f ms waiting on the GPU and %.1f ms the CPU's %s\n",
                1e3 * g->t_step / dec, 1e3 * g->t_wait / dec, 1e3 * g->t_moe / dec,
                g->experts_on ? "choice and loads of the routed experts" : "routed experts");
    if (g->prompt_n)
        fprintf(stderr, "[qwen38-metal] prompts on the GPU: %.2f s for %llu rows (%.1f rows/s), of which %.2f s waiting on "
                        "the GPU and %.2f s the CPU's %s\n",
                g->t_prompt, g->prompt_rows, g->t_prompt > 0 ? g->prompt_rows / g->t_prompt : 0.0, g->t_pwait, g->t_pmoe,
                g->experts_on ? "choice and loads of the routed experts" : "routed experts");
    if (g->experts_on && g->profile)
        fprintf(stderr, "[qwen38-metal] the routing of the forwards that wait: %.2f s on the CPU (choices read from the "
                        "GPU's from %d rows)\n", g->t_route, g->route_rows);
    if (g->experts_on)
        fprintf(stderr, "[qwen38-metal] routed experts of %llu layers on the GPU, %llu on the CPU (%llu loaded in groups); "
                        "%.2f GiB of expert slots in Metal heaps\n", g->moe_gpu, g->moe_cpu, g->moe_groups,
                (double)g->expert_bytes / 1073741824.0);
    if (g->ahead_fw)
        fprintf(stderr, "[qwen38-metal] ahead of their routers: %llu forwards (%llu pipelined) in %llu windows, %llu layers "
                        "ran ahead, %llu stopped at an expert not cached (%.1f a forward)\n", g->ahead_fw, g->pipe_fw,
                g->ahead_windows, g->ahead_layers, g->ahead_stops, (double)g->ahead_stops / (double)g->ahead_fw);
    if (g->pipe_fw)
        fprintf(stderr, "[qwen38-metal] read ahead: %llu experts (%llu of them routed to; %llu not, their cache "
                        "growing past its heaps) in %.2f s; %.2f s waiting for the guesses\n", g->pf_loads, g->pf_used, g->pf_skipped,
                g->t_pf, g->t_gwait);
    if (g->pipe_fw && g->profile)
        fprintf(stderr, "[qwen38-metal] pipelined: a forward %.2f ms encoding, %.2f ms the stops' experts, %.2f ms waiting for "
                        "the last batch\n", 1e3 * g->t_penc / g->pipe_fw, 1e3 * g->t_pstop / g->pipe_fw, 1e3 * g->t_pend / g->pipe_fw);
    if (dec && g->profile)
        fprintf(stderr, "[qwen38-metal] the GPU's own time a step: %.1f ms\n", g->gpu_ms / (double)dec);
    if (g->step_n >= 4) {   /* the first steps against the rest (a prompt's state and slots taken up) */
        int n = g->step_n, h = n / 2;
        double late = 0;
        for (int i = h; i < n; i++) late += g->step_ms[i];
        fprintf(stderr, "[qwen38-metal] GPU steps: the first three %.1f, %.1f and %.1f ms; the last %d %.1f ms each\n",
                g->step_ms[0], g->step_ms[1], g->step_ms[2], n - h, late / (n - h));
    }
    if (g->mtp_passes || g->mtp_host)
        fprintf(stderr, "[qwen38-metal] MTP head on the GPU: %llu passes (%llu rows, %llu drafts) in %.2f s, of which %.2f s "
                        "waiting on the GPU and %.2f s the CPU's choice and loads of its experts; its routed experts on the "
                        "GPU in %llu passes' segments, on the CPU in %llu; %llu passes the CPU's\n", g->mtp_passes, g->mtp_rows,
                g->mtp_drafts, g->t_mtp, g->t_mtp_wait, g->t_mtp_moe, g->mtp_moe_gpu, g->mtp_moe_cpu, g->mtp_host);
    if (g->lm_chunks)
        fprintf(stderr, "[qwen38-metal] prompts layer by layer: %llu chunks of up to %d rows in %llu segments (%llu with the "
                        "host's streams in place)\n", g->lm_chunks, g->lm_rows / g->seg_rows * g->seg_rows, g->lm_segments,
                g->lm_wrapped);
    if (g->qsa_layers)
        fprintf(stderr, "[qwen38-metal] QSA's selection on the GPU: %llu layer rows (%llu of them prompts')\n",
                g->qsa_layers, g->qsa_prompt);
    if (g->check)
        fprintf(stderr, "[qwen38-metal] QSA check: %llu selections, %llu differ from the CPU's, %llu cut through equal "
                        "scores; scores: %llu of %llu differ in bits; block keys: %llu of %llu; index queries: %llu "
                        "layers differ\n",
                g->check_layers, g->check_sel, g->check_ties, g->check_scores, g->check_scores_n,
                g->check_keys, g->check_keys_n, g->check_queries);
    if (g->kv_bytes[0] + g->kv_bytes[1] > 0)
        fprintf(stderr, "[qwen38-metal] KV rows on the GPU: %.1f MiB the host's own (wrapped), %.1f MiB mirrored\n",
                g->kv_bytes[0] / 1048576.0, g->kv_bytes[1] / 1048576.0);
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

/* Whether the routed experts go to the GPU (experts_on; their buffers are the rows', q38m_rows_reserve),
 * before the first expert is loaded: from then on every slot of the cache is cut from the Metal heaps
 * (q38m_slot_storage). 1. */
static int q38m_experts_start(Model *m) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int K = c->topk;
    const char *ev = getenv("Q38_METAL_EXPERTS"), *why = NULL;
    if (ev && *ev && !atoi(ev)) why = "Q38_METAL_EXPERTS=0";
    else if (!g_q38_gguf) why = "not a GGUF's experts";
    else if (K < 1 || K > 8) why = "more than 8 experts a token";
    g->et = why ? NULL : (q36_gq_experts *)calloc((size_t)c->layers + 1, sizeof(q36_gq_experts));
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
    g->experts_on = 1;
    /* the MTP head's routed experts: on the GPU where its cache and types allow, else the CPU's (q38_moe_ex) */
    const char *hwhy = NULL;
    if (m->mtp && (m->cache[c->layers].cap < K || !q38m_expert_types(m, c->layers, &g->et[c->layers], &hwhy)))
        g->mtp_cpu_experts = 1;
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

/* Layer `layer`'s routed experts for n rows after its router's logits are in (g->lg): each row routed
 * on the host as the CPU routes a decode row, the chosen experts in the cache (a miss read from the
 * file), and gate-up and down encoded on their slots, a row's choices grouped by expert (the pairs:
 * a slot of eight in bits 28..30, the choice r K + k below); the gated sum follows in the next HC apply
 * (q38k_hc_apply_moe). Where the layer's cache holds every expert the rows chose, one load; else groups
 * of half the cache (the experts it holds first), the GPU through a group's products before the group
 * after the next one is loaded (the LRU takes the slots of the oldest: none of the group running nor
 * of the one loading). 1 done, 0 left to the CPU (a cache under the top-k, a slot on the host, a load
 * refused) with the GPU idle, -1 a kernel refused. */
static int q38m_experts(Model *m, int layer, int n, int gpu_routed) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int H = c->hidden, I = c->inter, K = c->topk, E = c->experts, NK = n * K;
    LCache *lc = &m->cache[layer];
    if (lc->cap < K) return 0;   /* the RAM floor froze the cache under the top-k */
    double t0 = now_s();
    int *idx = g->eidx;
    float *gates = g->egate;
    if (gpu_routed) {   /* q38_route's choices and gates (the same bits) */
        memcpy(idx, q36_tensor_data(g->rids), (size_t)NK * sizeof(int));
        memcpy(gates, q36_tensor_data(g->ew), (size_t)NK * sizeof(float));
        for (int r = 0; r < n; r++) rt_route(layer, r, idx + (size_t)r * K, gates + (size_t)r * K, K);
    } else {
        memcpy(g->lgh, q36_tensor_data(g->lg), (size_t)n * E * sizeof(float));
        for (int r = 0; r < n; r++) {
            q38_route_row(m, layer, g->lgh + (size_t)r * E, idx + (size_t)r * K, gates + (size_t)r * K);
            rt_route(layer, r, idx + (size_t)r * K, gates + (size_t)r * K, K);
        }
    }
    rt_trace_end();
    g->t_route += now_s() - t0;
    /* the experts chosen, those the cache holds first; each one's choices together in the pairs */
    int *cnt = g->ework, *order = cnt + E, *start = order + E, *fill = start + E;
    memset(cnt, 0, (size_t)E * sizeof(int));
    for (int p = 0; p < NK; p++) {
        if (idx[p] < 0 || idx[p] >= E) return 0;
        cnt[idx[p]]++;
    }
    int D = 0, C = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int e = 0; e < E; e++)
            if (cnt[e] && (lc->by_expert[e] >= 0) == !pass) order[D++] = e;
        if (!pass) C = D;   /* the cached ones */
    }
    /* the groups: with the cache holding them all, the cached ones (their products running while the misses
     * are read) then the misses, as one load takes them (the cached ones touched first, the victims the least
     * recent others: the same slots and books); else groups of half the cache */
    int gsz = D <= lc->cap ? D : lc->cap / 2 > 0 ? lc->cap / 2 : 1, split = D <= lc->cap && C > 0 && C < D ? C : 0;
    uint32_t *pairs = (uint32_t *)q36_tensor_data(g->pairs);
    float *w = (float *)q36_tensor_data(g->ew);
    for (int j = 0, at = 0; j < D; j++) {
        start[order[j]] = fill[order[j]] = at;
        at += cnt[order[j]];
        int g0 = split ? (j < split ? 0 : split) : j - j % gsz;
        cnt[order[j]] = (j - g0) % 8;   /* from here on: the expert's slot of its eight */
    }
    for (int p = 0; p < NK; p++) {
        pairs[fill[idx[p]]++] = ((uint32_t)cnt[idx[p]] << 28) | (uint32_t)p;
        w[p] = gates[p];
    }
    const q36_gq_experts *t = &g->et[layer];
    Slot **slot = (Slot **)g->eslot;
    int mk[2] = {0, 0};
    if (D > gsz) g->moe_groups++;
    for (int gi = 0, g0 = 0, gn; g0 < D; gi++, g0 += gn) {
        gn = split ? (gi ? D - split : split) : D - g0 < gsz ? D - g0 : gsz;
        if (gi >= 2 && !q36_gpu_wait_mark(mk[gi % 2])) return -1;   /* the group before the last: its slots free */
        if (gn > lc->cap) { q36_gpu_sync(); return 0; }   /* the cap fell (the RAM floor) */
        if (gn < 2 || !q38_expert_get_batch(m, layer, order + g0, gn, slot))
            for (int j = 0; j < gn; j++) slot[j] = q38_expert_get(m, layer, order[g0 + j]);   /* none evicts another */
        for (int j = 0; j < gn; j++)
            if (!slot[j]->mtl) { q36_gpu_sync(); return 0; }
        for (int s0 = 0; s0 < gn; s0 += 8) {   /* eight slots a call */
            int sn = gn - s0 < 8 ? gn - s0 : 8;
            q36_tensor *bind[8] = {0};
            for (int j = 0; j < sn; j++) bind[j] = (q36_tensor *)slot[s0 + j]->mtl;
            int a = start[order[g0 + s0]], b = g0 + s0 + sn < D ? start[order[g0 + s0 + sn]] : NK;
            if (!q36_expert_gate_up_gq(g->eh, g->mixed, g->pairs, a, b - a, bind, n, H, I, K, t) ||
                !q36_expert_down_gq(g->ey, g->eh, g->pairs, a, b - a, bind, n, H, I, K, t)) return -1;
        }
        if (g0 + gn < D && !(mk[gi % 2] = q36_gpu_mark())) return -1;
    }
    return 1;
}

/* ---- the rows' buffers ---------------------------------------------------------------- */
static void q38m_rows_free(void) {
    Q38Metal *g = &g_q38m;
    q36_tensor **t[] = {&g->hyper, &g->hn, &g->low, &g->mix, &g->mixed, &g->inja, &g->injm, &g->blk, &g->q, &g->k,
                        &g->v, &g->qo, &g->heads, &g->ip, &g->iq, &g->qkv, &g->z, &g->dnb, &g->dna, &g->convo, &g->dny,
                        &g->lg, &g->sgv, &g->suv, &g->shv, &g->ds, &g->sgd, &g->routed, &g->emb, &g->keys, &g->val,
                        &g->gated, &g->normv, &g->pkn, &g->pqn, &g->rot, &g->pairs, &g->eh, &g->ey, &g->ew, &g->rids,
                        &g->ones};
    for (size_t k = 0; k < sizeof t / sizeof t[0]; k++) { q36_tensor_free(*t[k]); *t[k] = NULL; }
    free(g->host_routed); free(g->lgh); free(g->egate); free(g->eidx);
    g->host_routed = g->lgh = g->egate = NULL; g->eidx = NULL;
    g->rows_cap = g->prows_cap = g->hrows_cap = 0;
}
/* Every row's buffer (none when they hold as many already; with the GPU idle when they grow or shrink):
 * a segment's scratch for `rows` rows; the buffers a layer's segments share in a prompt run layer by layer
 * (q38m_seg_bind's: the MoE's input, its pending output and gates, the router's logits, the n-gram rows,
 * the angles, the choices) for `prows` rows, the streams for `hrows` (a prompt's streams the host's own,
 * wrapped: a segment's). A prompt in segments: all three the segment's. 0 when out of memory: none is
 * left. */
static int q38m_rows_reserve(Model *m, int rows, int prows, int hrows) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    if (prows < rows) prows = rows;
    if (hrows < rows) hrows = rows;
    if (rows == g->rows_cap && prows == g->prows_cap && hrows == g->hrows_cap) return 1;
    q38m_rows_free();
    size_t n = (size_t)rows, np = (size_t)prows, nh = (size_t)hrows;
    int H = c->hidden, W = c->hc_width, C = c->hc_count, D = c->head_dim, K = c->topk > 0 ? c->topk : 1;
    int V = c->dn_vheads * c->dn_vdim, CD = c->dn_conv_dim, KVD = c->kv_heads * D, QD = c->q_heads * D;
    int IQ = c->idx_qheads, ID = c->idx_dim, E = c->experts > 0 ? c->experts : 1, SI = c->shared_inter;
    int ok = 1;
#define Q38M_T(f, k) (ok = ok && (g->f = q36_tensor_new(n * (size_t)(k) * sizeof(float))) != NULL)
#define Q38M_P(f, k) (ok = ok && (g->f = q36_tensor_new(np * (size_t)(k) * sizeof(float))) != NULL)
    ok = ok && (g->hyper = q36_tensor_new(nh * (size_t)W * sizeof(float))) != NULL;
    Q38M_T(hn, W); Q38M_T(low, c->hc_rank); Q38M_T(mix, W); Q38M_P(mixed, H); Q38M_T(inja, C);
    Q38M_P(injm, C); Q38M_T(blk, H); Q38M_T(q, 2 * QD); Q38M_T(k, KVD); Q38M_T(v, KVD); Q38M_T(qo, QD);
    Q38M_T(heads, QD); Q38M_T(ip, (IQ + 1) * ID); Q38M_T(iq, IQ * ID); Q38M_T(qkv, CD); Q38M_T(z, V);
    Q38M_T(dnb, c->dn_vheads); Q38M_T(dna, c->dn_vheads); Q38M_T(convo, CD); Q38M_T(dny, V); Q38M_P(lg, E);
    Q38M_T(sgv, SI); Q38M_T(suv, SI); Q38M_T(shv, SI); Q38M_P(ds, H); Q38M_P(sgd, 1);
    Q38M_P(emb, c->ple_dim > 0 ? c->ple_dim : 1); Q38M_T(keys, W); Q38M_T(val, H); Q38M_T(gated, W);
    Q38M_T(normv, W); Q38M_T(pkn, W); Q38M_T(pqn, W); Q38M_P(rot, c->rotary_dim > 0 ? c->rotary_dim : 2);
    Q38M_P(pairs, K); Q38M_P(ew, K); Q38M_P(rids, K); Q38M_T(ones, C);
    if (g->experts_on) {
        Q38M_P(eh, (size_t)K * c->inter); Q38M_P(ey, (size_t)K * H);
        /* the CPU's routed sum (a layer the GPU's experts could not take) in the experts' outputs' bytes:
         * the HC apply reads one or the other, and the experts after it write them once it has */
        ok = ok && (g->routed = q36_tensor_view(g->ey, 0, np * H * sizeof(float))) != NULL;
    } else Q38M_P(routed, H);
#undef Q38M_T
#undef Q38M_P
    ok = ok && (g->host_routed = (float *)malloc(np * H * sizeof(float))) &&
         (g->lgh = (float *)malloc(np * E * sizeof(float))) && (g->egate = (float *)malloc(np * K * sizeof(float))) &&
         (g->eidx = (int *)malloc(np * K * sizeof(int)));
    if (!ok) { q38m_rows_free(); return 0; }
    float *one = (float *)q36_tensor_data(g->ones);
    for (size_t k = 0; k < n * (size_t)C; k++) one[k] = 1.f;
    g->rows_cap = rows; g->prows_cap = prows; g->hrows_cap = hrows;
    return 1;
}

/* ---- a decode step ahead of its routers (Q38_METAL_AHEAD) ----------------------------------
 * A step that waits stops the GPU at every layer: the CPU reads the router's logits, routes, finds the
 * experts' slots and encodes their kernels with them (q38m_experts). Here the GPU routes (q38_route:
 * q38_route_row's bits, the host's expf and double sums emulated) and the experts' kernels find their
 * slots in a table of GPU addresses, every layer's experts by key layer E + expert (q36_expert_*_gq_tab),
 * so the layers of a window are encoded at once, before any router has run, and the GPU runs them
 * without a wait. The table is the CPU's caches as they stand (q38m_table_sync, before each window: a
 * slot's address where the layer's cache holds the expert and the slot is cut from the Metal heaps,
 * else absent). A router that chooses an expert not in the table sets the gate (q36_gpu_gate) with its
 * layer, and every kernel encoded after it does nothing: the state is as that layer's trunk, router and
 * shared expert left it. After the window's wait the CPU takes the layers that ran into its books as a
 * step that waits would have (the cache's recency and counts, q38m_ahead_books: the same calls, the
 * same order), and the layer that stopped as such a step does (q38m_experts: the misses read from the
 * file); the next window goes on from the layer after it. A window runs up to the first layer that has
 * stopped a step more often than not lately (the whole step when every expert is cached), or
 * Q38_METAL_AHEAD_WINDOW=N layers; the last window carries the final mixer and lm_head. Decode steps and
 * verifies (8 rows at most, the experts' table kernels' limit); prompts wait (q38m_experts).
 * When: every layer's cache holding all of its experts (nothing to read: a step is one batch); with a
 * smaller cache only when asked, Q38_METAL_AHEAD=1 layer by layer with the experts read ahead (q38m_pipe,
 * below) or Q38_METAL_AHEAD_WINDOW=N in windows: on Qwen4-35B-A3B with a cache of 165 of 256 a layer (a
 * 32 GB M1 Max) neither decoded faster than the steps that wait (13.7 to 13.9 against 14.1 to 14.6 tok/s,
 * 19.8 against 19.7 over 512 tokens): about a choice a layer misses, and the misses' reads (0.7 to 0.8 ms
 * an expert) are as long as the GPU's work. Q38_METAL_AHEAD=0: every step waits. */
static void q38m_ahead_start(Model *m) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    const char *ev = getenv("Q38_METAL_AHEAD"), *why = NULL;
    int want = ev && *ev ? atoi(ev) : 1, asked = ev && *ev && want > 0;
    const int E = c->experts, K = c->topk, keys = c->layers * E;
    if (want <= 0) why = "Q38_METAL_AHEAD=0";
    else if (!g->experts_on) why = "the routed experts are not on the GPU";
    else if (E > 512 || K > 8) why = "more than 512 experts a layer or 8 a token";
    else if (!q36_slot_table_supported() || !q36_slot_table_commit()) why = "it needs Metal 3, macOS 15 and the slots cut from heaps";
    else if (!q36_gpu_gate()) why = "no gate";
    if (why) { fprintf(stderr, "[qwen38-metal] decode steps wait for their routers: %s\n", why); return; }
    size_t rk = (size_t)Q38_SPEC_ROWS * K;
    g->tab = q36_tensor_new((size_t)keys * 8);
    g->present = q36_tensor_new((size_t)keys);
    g->factors = q36_tensor_new((size_t)keys * 3 * sizeof(float));
    g->aids = q36_tensor_new((size_t)c->layers * rk * 4);
    g->agates = q36_tensor_new((size_t)c->layers * rk * 4);
    g->aidv = (q36_tensor **)calloc((size_t)c->layers, sizeof(q36_tensor *));
    g->agv = (q36_tensor **)calloc((size_t)c->layers, sizeof(q36_tensor *));
    g->slot_addr = (uint64_t **)calloc((size_t)c->layers, sizeof(uint64_t *));
    g->miss_avg = (float *)calloc((size_t)c->layers, sizeof(float));
    g->pk_save = (int *)calloc((size_t)c->layers, sizeof(int));
    g->qsa_save = (unsigned long long *)calloc((size_t)2 * c->layers + 2, sizeof(unsigned long long));
    int maxcap = 1;
    for (int i = 0; i < c->layers; i++) if (m->cache[i].cap > maxcap) maxcap = m->cache[i].cap;
    g->gmixed = q36_tensor_new((size_t)Q38_SPEC_ROWS * c->hidden * 4);
    g->glg = q36_tensor_new((size_t)Q38_SPEC_ROWS * E * 4);
    const char *gk = getenv("Q38_METAL_GUESS");
    g->guess_k = gk && *gk ? atoi(gk) : K;
    if (g->guess_k < 1) g->guess_k = 1;
    if (g->guess_k > 16) g->guess_k = 16;
    if (g->guess_k > E) g->guess_k = E;
    size_t rg = (size_t)Q38_SPEC_ROWS * g->guess_k;
    g->gids = q36_tensor_new((size_t)c->layers * rg * 4);
    g->gidv = (q36_tensor **)calloc((size_t)c->layers, sizeof(q36_tensor *));
    g->pf = (uint8_t *)calloc((size_t)keys, 1);
    g->pf_prot = (uint8_t *)calloc((size_t)maxcap, 1);
    g->pmark = (int *)calloc((size_t)c->layers + 2, sizeof(int));
    g->pk_at = (int *)calloc((size_t)c->layers, sizeof(int));
    g->qsa_at = (unsigned long long *)calloc((size_t)2 * c->layers, sizeof(unsigned long long));
    int ok = g->tab && g->present && g->factors && g->aids && g->agates && g->aidv && g->agv && g->slot_addr &&
             g->miss_avg && g->pk_save && g->qsa_save && g->gmixed && g->glg && g->gids && g->gidv && g->pf &&
             g->pf_prot && g->pmark && g->pk_at && g->qsa_at;
    for (int i = 0; ok && i < c->layers; i++)
        ok = (g->aidv[i] = q36_tensor_view(g->aids, (size_t)i * rk * 4, rk * 4)) &&
             (g->agv[i] = q36_tensor_view(g->agates, (size_t)i * rk * 4, rk * 4)) &&
             (g->slot_addr[i] = (uint64_t *)calloc((size_t)(m->cache[i].cap > 0 ? m->cache[i].cap : 1), 8)) &&
             (g->gidv[i] = q36_tensor_view(g->gids, (size_t)i * rg * 4, rg * 4));
    if (ok) {   /* a GGUF has no ".scale" companions: every factor 1 */
        float *f = (float *)q36_tensor_data(g->factors);
        for (size_t k = 0; k < (size_t)keys * 3; k++) f[k] = 1.f;
    }
    /* the GPU's expf against the host's on a sample of the negative floats and the ends */
    const int NS = 1 << 16;
    q36_tensor *xs = ok ? q36_tensor_new((size_t)NS * 4) : NULL, *ys = xs ? q36_tensor_new((size_t)NS * 4) : NULL;
    if (ys) {
        float *x = (float *)q36_tensor_data(xs);
        for (int i = 0; i < NS; i++) {
            uint32_t b = 0x80000000u + (uint32_t)((uint64_t)i * 0x7f800001ull / (NS - 1));
            if (i % 64 == 1) b = 0x80000000u + (uint32_t)i * 977u;   /* tiny ones, near 1 */
            memcpy(&x[i], &b, 4);
        }
        if (q38k_expf(ys, xs, NS) && q36_gpu_sync()) {
            const uint32_t *y = (const uint32_t *)q36_tensor_data(ys);
            for (int i = 0; i < NS; i++) {
                float e = expf(x[i]);
                uint32_t eb;
                memcpy(&eb, &e, 4);
                g->exp_bad += eb != y[i];
            }
        } else ok = 0;
    }
    q36_tensor_free(xs); q36_tensor_free(ys);
    if (!ok) { fprintf(stderr, "[qwen38-metal] decode steps wait for their routers: out of GPU memory\n"); return; }
    if (g->exp_bad)
        fprintf(stderr, "[qwen38-metal] the GPU's expf differs from this host's on %llu of %d floats: the routing on the GPU "
                        "may give other gates' bits than the CPU's (another libm)\n", g->exp_bad, NS);
    g->ahead = 1;
    const char *wv = getenv("Q38_METAL_AHEAD_WINDOW");
    int win = wv && *wv ? atoi(wv) : 0;
    g->ahead_window = win > 0 ? (win < c->layers ? win : c->layers) : 0;
    /* a cache short of a layer's experts: the steps wait (measured the faster there, q38m_pipe's note), unless
     * asked: Q38_METAL_AHEAD=1 pipelined, Q38_METAL_AHEAD_WINDOW=N windows */
    g->pipe = g->ahead_window ? 2 : asked ? 1 : 0;
    char window[64] = "";
    if (g->ahead_window) snprintf(window, sizeof window, "in windows of %d layers", g->ahead_window);
    fprintf(stderr, "[qwen38-metal] decode steps and verifies ahead of their routers (routed on the GPU, the experts by a "
                    "table): with every expert cached a step in one batch; with a smaller cache %s; Q38_METAL_AHEAD=0: "
                    "every step waits\n",
            g->pipe == 2 ? window : g->pipe ? "layer by layer, each layer's experts guessed early and read while the GPU "
                                             "runs its trunk" : "they wait for their routers (Q38_METAL_AHEAD=1: ahead, "
                                                                "layer by layer)");
}

/* Layers [i0, i1)'s table as their caches stand (the GPU idle): an expert's slot address where its layer's
 * cache holds it in a slot cut from the heaps, else absent. */
static void q38m_table_sync(Model *m, int i0, int i1) {
    Q38Metal *g = &g_q38m; const int E = m->c.experts;
    uint64_t *tab = (uint64_t *)q36_tensor_data(g->tab);
    uint8_t *pr = (uint8_t *)q36_tensor_data(g->present);
    for (int i = i0; i < i1; i++) {
        LCache *lc = &m->cache[i];
        uint64_t *sa = g->slot_addr[i];
        for (int e = 0; e < E; e++) {
            int si = lc->by_expert[e];
            uint64_t a = 0;
            if (si >= 0 && si < lc->n && lc->slots[si].eid == e && lc->slots[si].mtl) {
                if (!sa[si]) sa[si] = q36_slot_address((q36_tensor *)lc->slots[si].mtl);
                a = sa[si];
            }
            tab[(size_t)i * E + e] = a;
            pr[(size_t)i * E + e] = a != 0;
        }
    }
}

/* The choices of a layer (n rows, ids) that were read ahead (q38m_prefetch) and are routed to now: they
 * were read for this choice, a miss (the cache counted a hit), read ahead. */
static void q38m_pf_note(Model *m, int layer, const int *ids, int nk) {
    Q38Metal *g = &g_q38m; const int E = m->c.experts;
    uint8_t *pf = g->pf + (size_t)layer * E;
    for (int p = 0; p < nk; p++) {
        int e = ids[p];
        if (e < 0 || e >= E || !pf[e]) continue;
        pf[e] = 0;
        m->hits--; m->miss++;
        g->pf_used++;
    }
}

/* A layer that ran whole ahead: its rows' choices into the books as q38m_experts would have taken them
 * (the route trace, the experts in the cache: every one a hit, in the same order, so the recency, the
 * counts and the usage history are a waiting step's). 0 if one is not in the cache after all. */
static int q38m_ahead_books(Model *m, int layer, int n) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    const int K = c->topk, E = c->experts, NK = n * K;
    const int *idx = (const int *)q36_tensor_data(g->aidv[layer]);
    const float *gates = (const float *)q36_tensor_data(g->agv[layer]);
    for (int r = 0; r < n; r++) rt_route(layer, r, idx + (size_t)r * K, gates + (size_t)r * K, K);
    rt_trace_end();
    LCache *lc = &m->cache[layer];
    int *cnt = g->ework, *order = cnt + E;
    memset(cnt, 0, (size_t)E * sizeof(int));
    for (int p = 0; p < NK; p++) {
        if (idx[p] < 0 || idx[p] >= E || lc->by_expert[idx[p]] < 0) return 0;
        cnt[idx[p]]++;
    }
    int D = 0;
    for (int e = 0; e < E; e++) if (cnt[e]) order[D++] = e;
    Slot **slot = (Slot **)g->eslot;
    if (D < 2 || !q38_expert_get_batch(m, layer, order, D, slot))
        for (int j = 0; j < D; j++) slot[j] = q38_expert_get(m, layer, order[j]);
    q38m_pf_note(m, layer, order, D);
    return 1;
}

/* The layer a window that starts at i0 ends before: Q38_METAL_AHEAD=N's N layers on, else the first layer
 * that stopped a step more often than not lately (it is likely to stop this one, and the layers behind it
 * would do nothing yet cost their dispatches), included. */
static int q38m_ahead_end(int i0, int layers) {
    Q38Metal *g = &g_q38m;
    if (g->ahead_window) return i0 + g->ahead_window < layers ? i0 + g->ahead_window : layers;
    int end = i0;
    while (end < layers)
        if (g->miss_avg[end++] > 0.5f) break;
    return end;
}

/* The MTP head's layer (index c.layers: attention with QSA, the MoE) and its input and mixer as the GPU reads
 * them (mtp_on), with the model's: q38m_mtp_rows runs the head's passes. Its routed experts go through the
 * same slots of its own cache (the CPU's books), on the GPU where its types allow. Off with a reason (the
 * head's passes stay the CPU's) where a weight's form or its RoPE base is not the model's. */
static void q38m_mtp_start(Model *m) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    if (!m->mtp) return;
    int L = c->layers, H = c->hidden, W = c->hc_width, D = c->head_dim, ID = c->idx_dim;
    Layer *l = &m->L[L]; Q38mLayer *HL = &g->L[L];
    const char *why = NULL;
    const char *ev = getenv("Q38_METAL_MTP");
    if (ev && *ev && !atoi(ev)) why = "Q38_METAL_MTP=0";
    else if (c->mtp_theta != c->theta) why = "its own RoPE base";
    else if (!(q38m_gr(&HL->ag, &l->attn_gr, W, 1, &why) && q38m_gr(&HL->mg, &l->mlp_gr, W, 1, &why) &&
               q38m_weight(&HL->router, &l->router, 0, 0, &why) && q38m_weight(&HL->sg, &l->sh_g, 0, 0, &why) &&
               q38m_weight(&HL->su, &l->sh_u, 0, 0, &why) && q38m_weight(&HL->sd, &l->sh_d, 0, 0, &why) &&
               q38m_rowvec(&HL->sgate, l->sh_gate, H) && q38m_weight(&HL->q, &l->q, 0, 0, &why) &&
               q38m_weight(&HL->k, &l->k, 0, 0, &why) && q38m_weight(&HL->v, &l->v, 0, 0, &why) &&
               q38m_weight(&HL->o, &l->o, 0, 0, &why) && q38m_weight(&HL->ik, &l->idx_qk, 0, 0, &why) &&
               (HL->qn = q38m_vec(l->qn, (size_t)D)) && (HL->kn = q38m_vec(l->kn, (size_t)D)) &&
               (HL->iqn = q38m_vec(l->idx_qn, (size_t)ID)) && (HL->ikn = q38m_vec(l->idx_kn, (size_t)ID)) &&
               q38m_weight(&g->mfe, &m->mtp_fc_emb, 0, 0, &why) && q38m_weight(&g->mfh, &m->mtp_fc_hid, 0, 0, &why) &&
               (g->mne = q38m_vec(m->mtp_norm_emb, (size_t)H)) && (g->mnh = q38m_vec(m->mtp_norm_hid, (size_t)W)) &&
               q38m_gr(&g->mmix, &m->mtp_mixer, W, 0, &why)))
        why = why ? why : "out of GPU memory";
    g->mtp_on = !why;
    if (why) fprintf(stderr, "[qwen38-metal] the MTP head's passes stay on the CPU: %s\n", why);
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
             c->idx_qheads * c->idx_dim > 4096 || c->rotary_dim > c->idx_dim ||
             c->idx_budget / c->idx_ratio < 1 ||
             (int64_t)(c->idx_budget / c->idx_ratio + 1) * c->idx_ratio - 1 > Q38_ATTN_ROWS) why = "indexer shape";
    else if (!q36_gpu_init()) why = "no usable Metal device";
    if (why) { fprintf(stderr, "[qwen38-metal] off: %s\n", why); return; }
    double t0 = now_s();
    g->L = (Q38mLayer *)calloc((size_t)c->layers + 1, sizeof(Q38mLayer));   /* + the MTP head's */
    g->kv_valid = (int *)calloc((size_t)c->layers + 1, sizeof(int));
    g->pk_valid = (int *)calloc((size_t)c->layers + 1, sizeof(int));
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
                 (L->iqn = q38m_vec(l->idx_qn, (size_t)ID)) && (L->ikn = q38m_vec(l->idx_kn, (size_t)ID));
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
    /* the buffers of no row: the logits of a verify's rows, the PLE ring, the attention's scratch of
     * Q38M_ATT_ROWS rows (or a verify's: the same chunks' sums), the QSA lists of as many */
    g->sel_stride = (c->idx_budget / c->idx_ratio + 1) * c->idx_ratio;
    ok = ok && (g->logits = q36_tensor_new((size_t)Q38_SPEC_ROWS * c->vocab * 4)) &&
         (g->pring = q36_tensor_new((size_t)W * (SL > 0 ? SL : 1) * 4)) &&
         (g->att_sc = q36_tensor_new((size_t)Q38M_ATT_ROWS * c->q_heads * Q38_ATTN_ROWS * 4)) &&
         (g->att_part = q36_tensor_new((size_t)Q38M_ATT_ROWS * (Q38_ATTN_ROWS / Q38M_ATT_CHUNK) * QD * 4)) &&
         (g->sel = q36_tensor_new((size_t)Q38M_ATT_ROWS * g->sel_stride * 4)) &&
         (g->ework = (int *)calloc((size_t)4 * c->experts, sizeof(int))) &&
         (g->eslot = (void **)calloc((size_t)c->experts, sizeof(void *)));
    (void)KVD; (void)IQ; (void)V; (void)CD; (void)R;
    if (!ok) {
        /* the weights moved into Metal buffers stay valid for the CPU: only the path is off */
        fprintf(stderr, "[qwen38-metal] off: %s\n", why ? why : "out of GPU memory");
        return;
    }
    q38m_mtp_start(m);
    if (!q38m_experts_start(m)) return;
    if (!q38m_rows_reserve(m, Q38_SPEC_ROWS, Q38_SPEC_ROWS, Q38_SPEC_ROWS)) {
        fprintf(stderr, "[qwen38-metal] off: out of GPU memory for a verify's rows\n");
        return;
    }
    q38m_ahead_start(m);
    const char *rr = getenv("Q38_METAL_ROUTE_ROWS");
    g->route_rows = rr && *rr ? atoi(rr) : Q38_SPEC_ROWS + 1;
    const char *de = getenv("Q38_METAL_DECLINE_EVERY");
    g->decline_every = de && *de ? atoi(de) : 0;
    const char *pf = getenv("Q38_METAL_PROFILE");
    g->profile = pf && *pf == '1';
    const char *qc = getenv("Q38_METAL_QSA_CHECK");
    g->check = qc && *qc == '1';
    const char *kw = getenv("Q38_METAL_KV_WRAP");
    g->no_wrap = kw && *kw && !atoi(kw);
    const char *pe = getenv("Q38_METAL_PROMPT"), *ve = getenv("Q38_METAL_VERIFY"), *se = getenv("Q38_METAL_PROMPT_ROWS");
    g->prompts = !(pe && *pe && !atoi(pe));
    g->verifies = !(ve && *ve && !atoi(ve));
    g->seg_rows = se && *se ? atoi(se) : Q38M_PROMPT_ROWS;
    if (g->seg_rows < Q38_SPEC_ROWS) g->seg_rows = Q38_SPEC_ROWS;
    if (g->seg_rows > 8192) g->seg_rows = 8192;
    const char *le = getenv("Q38_METAL_LAYER_ROWS");
    g->lm_rows = le && *le ? atoi(le) : Q38M_LAYER_ROWS;
    if (g->lm_rows < 0) g->lm_rows = 0;
    if (g->lm_rows > 65536) g->lm_rows = 65536;
    g->on = 1;
    g->dn_where = Q38M_HOST; g->host_zero = 1;
    atexit(q38m_report);
    fprintf(stderr, "[qwen38-metal] graph ready on %s: %d layers, the final mixer and lm_head on the GPU, the routed "
                    "experts on the %s; %.2f GiB in Metal buffers (the weights shared with the CPU), %s kernels, "
                    "QSA's selection on the GPU past %d positions; decode steps, %s and %s on the GPU, in %.1fs "
                    "(COLI_METAL=0: the CPU)\n",
            q36_gpu_device_name(), c->layers, g->experts_on ? "GPU (the CPU picks and loads them)" : "CPU",
            g->gpu_bytes / 1073741824.0, q36_gpu_is_exact() ? "exact" : "fast",
            c->idx_budget + c->idx_ratio - 1, g->verifies ? "verifies" : "no verify (Q38_METAL_VERIFY=0)",
            g->prompts ? "prompts" : "no prompt (Q38_METAL_PROMPT=0)", now_s() - t0);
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
    g_q38m.dn_where = Q38M_HOST; g_q38m.host_zero = zero; g_q38m.snap_valid = 0;
}
/* Rows from `len` on are stale on the GPU: its KV mirror's from there go up again, and the block
 * keys of the blocks they touch are made again (the MTP head's too: a restore may rewrite them, and
 * making them again is all it costs otherwise). */
static void q38m_stale_from(Model *m, int len) {
    Q38Metal *g = &g_q38m;
    int nb = len / m->c.idx_ratio;
    for (int i = 0; i < q38m_nl(m); i++) {
        if (g->kv_valid[i] > len) g->kv_valid[i] = len;
        if (g->pk_valid[i] > nb) g->pk_valid[i] = nb;
    }
}
/* `len` positions stand (a rejected draft, a restore): the GPU's rows past them are stale. slot
 * >= 0: the state after the verify's row `slot` stands. A verify the GPU ran left its copy of that
 * state on the GPU (snap_valid rows): it is swapped in, as the host swaps its own (q38_spec_rollback,
 * whose copies the GPU did not write: the GPU's state is the truth). A verify the CPU ran: the host's
 * copy is, and the GPU takes it up. */
static void q38m_rollback(Model *m, int slot, int len) {
    Q38Metal *g = &g_q38m;
    if (!g->on) return;
    q38m_stale_from(m, len);
    if (slot >= 0 && slot < g->snap_valid && g->dn_where != Q38M_HOST) {
        Cfg *c = &m->c;
        for (int i = 0; i < c->layers; i++) {
            if (c->is_attn[i]) continue;
            Q38mLayer *L = &g->L[i];
            q36_tensor *t = L->state; L->state = L->snap_state[slot]; L->snap_state[slot] = t;
            t = L->ring; L->ring = L->snap_ring[slot]; L->snap_ring[slot] = t;
        }
        if (g->snap_pring[slot]) { q36_tensor *t = g->pring; g->pring = g->snap_pring[slot]; g->snap_pring[slot] = t; }
        g->dn_where = Q38M_DEV;
    } else if (slot >= 0) g->dn_where = Q38M_HOST, g->host_zero = 0;
    g->snap_valid = 0;
}
/* The CPU runs the forward at pos_base: its state current first, the GPU's rows from pos_base on stale. */
static void q38m_cpu_step(Model *m, int pos_base) {
    Q38Metal *g = &g_q38m;
    if (!g->on) return;
    q38m_sync_host(m);
    g->dn_where = Q38M_HOST; g->host_zero = 0; g->snap_valid = 0;
    q38m_stale_from(m, pos_base);
}
/* A verify's copies on the GPU for its first `rows` rows (allocated once, kept): 0 when out of memory. */
static int q38m_snaps(Model *m, int rows) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    for (int s = 0; s < rows && s < Q38_SPEC_SNAPS; s++) {
        for (int i = 0; i < c->layers; i++) {
            if (c->is_attn[i]) continue;
            Q38mLayer *L = &g->L[i];
            if (!L->snap_state[s] && !(L->snap_state[s] = q36_tensor_new(q38m_rec_n(c) * sizeof(float)))) return 0;
            if (!L->snap_ring[s] && !(L->snap_ring[s] = q36_tensor_new(q38m_conv_n(c) * sizeof(float)))) return 0;
        }
        if (c->ple_layer >= 0 && !g->snap_pring[s] &&
            !(g->snap_pring[s] = q36_tensor_new((q38m_ple_n(c) ? q38m_ple_n(c) : 1) * sizeof(float)))) return 0;
    }
    return 1;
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
/* A prompt's streams on the host, page aligned and a whole number of pages (q38_forward's, when the path is
 * on), so a prompt run layer by layer reads and writes them in place (q38m_forward wraps them): no copy of
 * every row's four streams on the GPU. */
static float *q38m_hyper_alloc(int64_t n) {
    float *p = q38_kv_falloc(n);
    g_q38m.hyper_own = p; g_q38m.hyper_own_n = (size_t)n;
    return p;
}

static void q38m_kv_drop(Q38mLayer *L) {
    q36_tensor_free(L->kc); q36_tensor_free(L->vc); q36_tensor_free(L->ikc); q36_tensor_free(L->bk);
    L->kc = L->vc = L->ikc = L->bk = NULL;
    L->hk = L->hv = L->hik = NULL; L->hcap = 0; L->wrapped = 0;
}
/* ensure_kv, before it frees the host's rows: the GPU's tensors of them go first. */
static void q38m_kv_release(Model *m) {
    Q38Metal *g = &g_q38m;
    if (!g->L) return;
    for (int i = 0; i < q38m_nl(m); i++) if (q38m_attn(&m->c, i)) q38m_kv_drop(&g->L[i]);
}
/* ensure_kv, after it allocated the host's rows with q38_kv_falloc: the arrays the GPU may wrap. */
static void q38m_kv_new(Model *m) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    if (!g->own) g->own = (float **)calloc((size_t)3 * (c->layers + 1), sizeof(float *));
    if (!g->own) return;
    for (int i = 0; i < q38m_nl(m); i++) {
        g->own[3 * i] = m->K[i]; g->own[3 * i + 1] = m->V[i]; g->own[3 * i + 2] = m->IK[i];
    }
    g->own_cap = m->kv_cap;
}
/* Layer i's tensors for the host's rows as they are now (the host may have reallocated them): its
 * K, V and index keys wrapped where q38_kv_falloc made them, else mirrored (all of them stale), the
 * block keys for its capacity. 0 when out of GPU memory. */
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
    g->kv_valid[i] = 0; g->pk_valid[i] = 0;
    if (!L->kc || !L->vc || !L->ikc || !L->bk) { q38m_kv_drop(L); return 0; }
    L->hk = m->K[i]; L->hv = m->V[i]; L->hik = m->IK[i]; L->hcap = m->kv_cap;
    return 1;
}
/* Every attention layer's tensors (q38m_kv_bind), the blocks' scores of Q38M_ATT_ROWS rows for the
 * capacity, and the blocks' angles up to `blocks`: the (cos, sin) of q38_rope at each block's first
 * position, as the host computes the row's. */
static int q38m_bind(Model *m, int blocks) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    g->kv_bytes[0] = g->kv_bytes[1] = 0;
    int nb = m->kv_cap / c->idx_ratio > 0 ? m->kv_cap / c->idx_ratio : 1;
    if (g->qsc_stride != nb) {
        q36_tensor_free(g->qsc);
        g->qsc = q36_tensor_new((size_t)Q38M_ATT_ROWS * nb * 4);
        g->qsc_stride = g->qsc ? nb : 0;
        if (!g->qsc) return 0;
    }
    for (int i = 0; i < q38m_nl(m); i++) {
        if (!q38m_attn(c, i)) continue;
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

/* A mirror's rows [t0, t1) of layer i: from the host (up) or to it (down); nothing for wrapped rows (one copy). */
static void q38m_kv_copy(Model *m, int i, int t0, int t1, int up) {
    Cfg *c = &m->c; Q38mLayer *L = &g_q38m.L[i];
    if (L->wrapped || t1 <= t0) return;
    int D = c->head_dim, ID = c->idx_dim, n = t1 - t0;
    size_t cap = (size_t)m->kv_cap;
    float *kc = q36_tensor_data(L->kc), *vc = q36_tensor_data(L->vc), *ikc = q36_tensor_data(L->ikc);
    for (int h = 0; h < c->kv_heads; h++) {
        size_t at = ((size_t)h * cap + t0) * D;
        if (up) { memcpy(kc + at, m->K[i] + at, (size_t)n * D * 4); memcpy(vc + at, m->V[i] + at, (size_t)n * D * 4); }
        else { memcpy(m->K[i] + at, kc + at, (size_t)n * D * 4); memcpy(m->V[i] + at, vc + at, (size_t)n * D * 4); }
    }
    if (up) memcpy(ikc + (size_t)t0 * ID, m->IK[i] + (size_t)t0 * ID, (size_t)n * ID * 4);
    else memcpy(m->IK[i] + (size_t)t0 * ID, ikc + (size_t)t0 * ID, (size_t)n * ID * 4);
}

/* Before a GPU step at pos: the host's state up if it is newer, the KV rows a mirror lacks. */
static void q38m_push(Model *m, int pos) {
    Q38Metal *g = &g_q38m;
    Cfg *c = &m->c;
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
        q38m_kv_copy(m, i, g->kv_valid[i], pos, 1);
        g->kv_valid[i] = pos;
    }
}

/* Q38_METAL_QSA_CHECK=1, after the GPU selected blocks for layer i's row at pos (the GPU idle):
 * q38_attention's phases A and B on the host, with the CPU's code, from the GPU's indexer row (ip)
 * and index keys, against what the GPU made: the index queries (giq), the block keys and scores
 * (gsc; bits) and the selection (gsel: the set of blocks). */
static void q38m_qsa_check(Model *m, int i, int pos, const float *ip, const float *giq, const float *gsc,
                           const int *gsel) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i]; Layer *l = &m->L[i];
    int IQ = c->idx_qheads, ID = c->idx_dim, R = c->idx_ratio, nb = (pos + 1) / R, take = c->idx_budget / R;
    const float *gpk = q36_tensor_data(L->bk);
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
    const float *IKl = q36_tensor_data(L->ikc);   /* the host's, or the mirror the GPU wrote */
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

/* The n-gram rows of the forward's rows s0 .. s0 + n - 1 (ids[s0 + r]) as q38_ple reads them, the
 * history moved on a row at a time and, for a verify's first snap_rows rows, kept after each
 * (q38c_ple_rows). */
static void q38m_ple_rows(Model *m, const int *ids, int s0, int n, float *emb) {
    Cfg *c = &m->c; int E = c->ngram_heads * c->ngram_head_dim;
    int64_t *hist = m->ple_history; int *hlen = &m->ple_history_len;
    for (int r = 0; r < n; r++) {
        int s = s0 + r, id = ids[s];
        float *e = emb + (size_t)r * E;
        int64_t p1 = *hlen >= 1 ? hist[*hlen - 1] : c->eos_id;
        int64_t p2 = *hlen >= 2 ? hist[*hlen - 2] : c->eos_id;
        if (m->ple_pref && s < m->ple_pref_rows) memcpy(e, m->ple_pref + (size_t)s * E, (size_t)E * sizeof(float));
        else for (int h = 0; h < c->ngram_heads; h++) {
            int ng = h < c->heads_per_ngram ? 2 : 3;
            q38_ple_row(m, q38_hash_row(m, h, ng, id, p1, p2), e + (int64_t)h * c->ngram_head_dim);
        }
        if (id == c->eos_id) *hlen = 0;
        else if (*hlen == 0) { hist[0] = id; *hlen = 1; }
        else if (*hlen == 1) { hist[1] = id; *hlen = 2; }
        else { hist[0] = hist[1]; hist[1] = id; }
        if (s < m->snap_rows) {   /* a verify: the history after this row */
            memcpy(m->snap_ple_history[s], m->ple_history, sizeof(m->snap_ple_history[s]));
            m->snap_ple_history_len[s] = m->ple_history_len;
        }
    }
}

/* ---- a forward's rows ------------------------------------------------------------------- */
/* q38_gr_read of n rows: out (and with inj the inject weights) from the streams */
static int q38m_gr_read_to(Model *m, const Q38mGr *r, q36_tensor *inj, int n, q36_tensor *out) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int H = c->hidden, C = c->hc_count, R = c->hc_rank;
    int ok = q38k_rmsnorm(g->hn, g->hyper, r->norm, n * C, H, H, H, H, C, 0, c->eps) && q38m_mm(g->low, g->hn, &r->down, n) &&
             q38k_ew(g->low, g->low, NULL, n * R, 0, (float)C) && q38m_mm(g->mix, g->low, &r->up, n) &&
             q38k_hc_mix(out, g->mix, g->hn, n, C, H);
    if (ok && inj) ok = q38m_mm(inj, g->hn, &r->inject, n) && q38k_ew(inj, inj, NULL, n * C, 1, (float)C);
    return ok;
}
static int q38m_gr_read(Model *m, const Q38mGr *r, q36_tensor *inj, int n) {
    return q38m_gr_read_to(m, r, inj, n, g_q38m.mixed);
}

/* The MoE's output of n rows (pending: 1 the CPU's routed sum in g->routed, 2 the GPU's experts in
 * g->ey with their gates in w) plus the gated shared expert, applied to the streams */
static int q38m_moe_apply(Model *m, int pending, q36_tensor *w, int n) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    if (pending == 2)
        return q38k_hc_apply_moe(g->hyper, g->injm, g->ey, w, c->topk, g->ds, g->sgd, n, c->hc_count, c->hidden);
    return q38k_hc_apply(g->hyper, g->injm, g->routed, g->ds, g->sgd, n, c->hc_count, c->hidden);
}

/* Attention layer i of n rows at pos0 (q38_attention): the projections, the index rows and keys,
 * the K and V rows into the caches, the block keys the rows complete, then the scores, selection
 * and attention a group of rows at a time, and the output projection into g->blk. */
static int q38m_attention(Model *m, int i, int n, int pos0) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i];
    int QH = c->q_heads, KVH = c->kv_heads, D = c->head_dim, IQ = c->idx_qheads, ID = c->idx_dim;
    int R = c->idx_ratio, take = c->idx_budget / R, half = c->rotary_dim / 2, cap = m->kv_cap;
    int ok = q38m_mm(g->q, g->mixed, &L->q, n) && q38m_mm(g->k, g->mixed, &L->k, n) && q38m_mm(g->v, g->mixed, &L->v, n) &&
             q38m_mm(g->ip, g->mixed, &L->ik, n) &&
             q38k_idx_prep(g->iq, L->ikc, g->ip, L->iqn, g->rot, n, IQ, ID, half, pos0, cap, c->eps) &&
             q38k_attn_prep(g->qo, L->kc, L->vc, g->q, g->k, g->v, L->qn, L->kn, g->rot, n, QH, KVH, D, half, pos0, cap,
                            q38_kv16(), c->eps);
    int blocks = (pos0 + n) / R;   /* the complete blocks the last row sees */
    if (ok && blocks > take && g->pk_valid[i] < blocks) {   /* the blocks made since (or all, after the CPU's) */
        int made = g->pk_valid[i];
        ok = q38k_qsa_pool(L->bk, L->ikc, L->ikn, g->rotb, ID, half, R, made, blocks - made, c->eps);
        g->pk_valid[i] = blocks;
    }
    /* a verify's rows (and a decode step's) as a decode step sums them, a prompt's in its chunks */
    int A = n <= Q38_SPEC_ROWS ? n : Q38M_ATT_ROWS, chunk = n <= Q38_SPEC_ROWS ? Q38_ATTN_CHUNK : Q38M_ATT_CHUNK;
    for (int a0 = 0; ok && a0 < n; a0 += A) {
        int an = n - a0 < A ? n - a0 : A, p0 = pos0 + a0, sel_rows = 0;
        for (int r = 0; r < an; r++) sel_rows += (p0 + r + 1) / R > take;
        if (sel_rows)
            ok = q38k_qsa_score(g->qsc, g->iq, L->bk, a0, an, IQ, ID, p0, R, take, g->qsc_stride, sqrtf((float)ID)) &&
                 q38k_qsa_select(g->sel, g->qsc, an, p0, take, R, g->qsc_stride, g->sel_stride);
        ok = ok && q38k_attn(g->heads, g->qo, g->q, L->kc, L->vc, g->sel, g->att_sc, g->att_part, a0, an, QH, KVH, D, p0,
                             cap, R, take, g->sel_stride, chunk);
        g->qsa_layers += (unsigned long long)sel_rows;
        if (g->in_prompt) g->qsa_prompt += (unsigned long long)sel_rows;
        if (ok && sel_rows && g->check) {   /* every selection of these rows on the host, the GPU idle */
            ok = q36_gpu_sync();
            /* a step ahead that stopped before this layer: it did nothing, and runs again (q38m_ahead_window) */
            int stopped = g->ahead && ((const uint32_t *)q36_tensor_data(q36_gpu_gate()))[0];
            for (int r = 0; ok && !stopped && r < an; r++)
                if ((p0 + r + 1) / R > take)
                    q38m_qsa_check(m, i, p0 + r, (const float *)q36_tensor_data(g->ip) + (size_t)(a0 + r) * (IQ + 1) * ID,
                                   (const float *)q36_tensor_data(g->iq) + (size_t)(a0 + r) * IQ * ID,
                                   (const float *)q36_tensor_data(g->qsc) + (size_t)r * g->qsc_stride,
                                   (const int *)q36_tensor_data(g->sel) + (size_t)r * g->sel_stride);
        }
    }
    return ok && q38m_mm(g->blk, g->heads, &L->o, n);
}

/* DeltaNet layer i of n rows (q38_deltanet), into g->blk; a verify's first ns rows a dispatch each,
 * the state and ring after each copied into its slot */
static int q38m_deltanet(Model *m, int i, int n, int ns) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i];
    int ok = q38m_mm(g->qkv, g->mixed, &L->qkv, n) && q38m_mm(g->z, g->mixed, &L->z, n) &&
             q38m_mm(g->dnb, g->mixed, &L->b, n) && q38m_mm(g->dna, g->mixed, &L->a, n);
    for (int r0 = 0; ok && r0 < n;) {
        int rn = r0 < ns ? 1 : n - r0;
        q36_tensor *snap = r0 < ns ? L->snap_ring[r0] : NULL;
        ok = q38k_dn_conv(g->convo, L->ring, g->qkv, L->conv, snap, r0, rn, c->dn_conv_dim, c->dn_convk);
        r0 += rn;
    }
    for (int r0 = 0; ok && r0 < n;) {
        int rn = r0 < ns ? 1 : n - r0;
        q36_tensor *snap = r0 < ns ? L->snap_state[r0] : NULL;
        ok = q38k_dn_rec(g->dny, L->state, g->convo, g->dnb, g->dna, g->z, L->alog, L->dt, L->norm, snap, r0, rn,
                         c->dn_vheads, c->dn_kheads, c->dn_kdim, c->dn_vdim, g_q38_dn_tiled, g_q38_a_direct, c->eps);
        r0 += rn;
    }
    return ok && q38m_mm(g->blk, g->dny, &L->out, n);
}

/* The PLE layer's n rows (q38_ple), added to the streams; a verify's first ns rows as DeltaNet's */
static int q38m_ple(Model *m, int n, int ns) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[c->ple_layer];
    int ok = q38m_mm(g->keys, g->emb, &L->pk, n) && q38m_mm(g->val, g->emb, &L->pv, n) &&
             q38k_ple_gate(g->gated, g->normv, g->pkn, g->pqn, g->keys, g->hyper, g->val, L->pnk, L->pnq, L->pncv, n,
                           c->hc_count, c->hidden, c->eps);
    for (int r0 = 0; ok && r0 < n;) {
        int rn = r0 < ns ? 1 : n - r0;
        ok = q38k_ple_conv(g->hyper, g->pring, g->gated, g->normv, L->pconv, r0 < ns ? g->snap_pring[r0] : NULL, r0, rn,
                           c->hc_width, c->ple_convk, c->ngram_size);
        r0 += rn;
    }
    return ok;
}

/* The layer's shared expert and its gate (n rows of g->mixed) */
static int q38m_shared(Model *m, int i, int n) {
    Q38Metal *g = &g_q38m; Q38mLayer *L = &g->L[i];
    return q38m_mm(g->sgv, g->mixed, &L->sg, n) && q38m_mm(g->suv, g->mixed, &L->su, n) &&
           q38k_ew(g->shv, g->sgv, g->suv, n * m->c.shared_inter, 2, 1.f) && q38m_mm(g->ds, g->shv, &L->sd, n) &&
           q38m_mm(g->sgd, g->mixed, &L->sgate, n);
}

/* Layer i up to its router's logits (g->lg): the last layer's MoE applied (pending, its gates w), the PLE,
 * the HC read, attention or DeltaNet, the HC apply and the MoE's HC read */
static int q38m_trunk(Model *m, int i, int n, int pos0, int ns, int pending, q36_tensor *w) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i];
    int ok = !pending || q38m_moe_apply(m, pending, w, n);
    if (ok && i == c->ple_layer) ok = q38m_ple(m, n, ns);
    ok = ok && q38m_gr_read(m, &L->ag, g->inja, n);
    ok = ok && (q38m_attn(c, i) ? q38m_attention(m, i, n, pos0) : q38m_deltanet(m, i, n, ns));
    return ok && q38k_hc_apply(g->hyper, g->inja, g->blk, NULL, NULL, n, c->hc_count, c->hidden) &&
           q38m_gr_read(m, &L->mg, g->injm, n) && q38m_mm(g->lg, g->mixed, &L->router, n);
}

/* The last layer's MoE applied, and with nl > 0 the final mixer and lm_head of the last nl rows into
 * g->logits (*view: a view to free once the GPU is through) */
static int q38m_tail(Model *m, int n, int nl, int pending, q36_tensor *w, q36_tensor **view) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int ok = q38m_moe_apply(m, pending, w, n);
    if (ok && nl > 0) {
        q36_tensor *x = g->mixed;
        if (nl < n) x = *view = q36_tensor_view(g->mixed, (size_t)(n - nl) * c->hidden * 4, (size_t)nl * c->hidden * 4);
        ok = x && q38m_gr_read(m, &g->fg, NULL, n) && q38m_mm(g->logits, x, &g->head, nl);
    }
    return ok;
}

/* Layers [i0, end) of n <= 8 rows ahead of their routers, in one batch (q38m_ahead_start), with the tail
 * behind the last layer. *pending and *w: the MoE the first layer applies, then the one the layer after
 * the window's does; *tail: the tail ran. Returns the layer to go on from (end, or the one after the layer
 * that stopped the window: its experts encoded as a waiting step encodes them), -1 when the GPU failed. */
static int q38m_ahead_window(Model *m, int i0, int end, int n, int pos0, int ns, int nl, int *pending, q36_tensor **w,
                             int *tail, double *t_wait, double *t_moe) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    const int E = c->experts, K = c->topk, layers = c->layers;
    uint32_t *gate = (uint32_t *)q36_tensor_data(q36_gpu_gate());
    q38m_table_sync(m, i0, end);
    for (int j = i0; j < end; j++) g->pk_save[j] = g->pk_valid[j];
    gate[0] = gate[1] = 0;
    q36_gpu_gate_scope(1);
    int ok = 1, p = *pending;
    q36_tensor *pw = *w, *view = NULL;
    unsigned long long *qs = g->qsa_save;   /* the QSA counts before each layer of the window */
    for (int j = i0; ok && j < end; j++) {
        qs[2 * (j - i0)] = g->qsa_layers; qs[2 * (j - i0) + 1] = g->qsa_prompt;
        ok = q38m_trunk(m, j, n, pos0, ns, p, pw) && q38m_shared(m, j, n) &&
             q38k_route(g->aidv[j], g->agv[j], g->lg, g->present, q36_gpu_gate(), n, E, K, c->norm_topk, j * E, j, 0) &&
             q36_expert_gate_up_gq_tab(g->eh, g->mixed, g->aidv[j], g->tab, g->present, q36_gpu_gate(), g->factors,
                                       j * E, E, n, c->hidden, c->inter, K, &g->et[j]) &&
             q36_expert_down_gq_tab(g->ey, g->eh, g->aidv[j], g->tab, g->present, q36_gpu_gate(), g->factors, j * E, E,
                                    n, c->hidden, c->inter, K, &g->et[j]);
        p = 2; pw = g->agv[j];
    }
    int with_tail = ok && end == layers;
    if (with_tail) ok = q38m_tail(m, n, nl, p, pw, &view);
    q36_gpu_gate_scope(0);
    if (ok && g->profile && n == 1) ok = q36_gpu_flush_timed(&g->gpu_ms);
    double tw = now_s();
    ok = q36_gpu_sync() && ok;
    *t_wait += now_s() - tw;
    q36_tensor_free(view);
    g->ahead_windows++;
    if (!ok) return -1;
    const char *bare = q36_gpu_gate_violation();
    if (bare) {
        fprintf(stderr, "[qwen38-metal] Q38_METAL_AHEAD: off, the kernel %s has no gate\n", bare);
        g->ahead = 0;
        if (gate[0]) {   /* it ran after a miss: the state is no layer's */
            fprintf(stderr, "[qwen38-metal] Q38_METAL_AHEAD: and it ran after a miss; run with Q38_METAL_AHEAD=0\n");
            return -1;
        }
    }
    int missed = gate[0] ? (int)gate[1] : end;
    if (missed < i0 || missed > end || (gate[0] && missed == end)) {
        fprintf(stderr, "[qwen38-metal] Q38_METAL_AHEAD: the gate names layer %d of a window of %d .. %d\n", missed, i0, end - 1);
        return -1;
    }
    double tm = now_s();
    for (int j = i0; j < missed; j++) {
        if (!q38m_ahead_books(m, j, n)) {
            fprintf(stderr, "[qwen38-metal] Q38_METAL_AHEAD: layer %d chose an expert its cache does not hold\n", j);
            return -1;
        }
        g->miss_avg[j] *= 0.75f;
        g->moe_gpu++;
        g->ahead_layers++;
    }
    if (missed == end) {
        *pending = 2; *w = g->agv[end - 1]; *tail = with_tail;
        *t_moe += now_s() - tm;
        return end;
    }
    /* layer `missed`: its trunk, router and shared expert ran, a choice is not cached. The layers after it
     * did nothing: their block keys and QSA counts as before them, the gate cleared. Its experts as a step
     * that waits takes them, the CPU routing its logits (the same choices and gates) and reading the misses. */
    g->ahead_stops++;
    g->miss_avg[missed] = g->miss_avg[missed] * 0.75f + 0.25f;
    for (int j = missed + 1; j < end; j++) g->pk_valid[j] = g->pk_save[j];
    if (missed + 1 < end) { g->qsa_layers = qs[2 * (missed + 1 - i0)]; g->qsa_prompt = qs[2 * (missed + 1 - i0) + 1]; }
    gate[0] = gate[1] = 0;
    int on_gpu = q38m_experts(m, missed, n, 0);
    if (on_gpu < 0) return -1;
    if (on_gpu) {
        g->moe_gpu++;
        *pending = 2; *w = g->ew;
    } else {   /* the GPU idle: the CPU may take any slot */
        q38_moe_ex(m, &m->L[missed], missed, (const float *)q36_tensor_data(g->mixed), n, g->host_routed,
                   (const float *)q36_tensor_data(g->lg), 1);
        memcpy(q36_tensor_data(g->routed), g->host_routed, (size_t)n * c->hidden * sizeof(float));
        g->moe_cpu++;
        *pending = 1;
    }
    *t_moe += now_s() - tm;
    return missed + 1;
}

/* ---- the pipelined step (q38m_pipe) ------------------------------------------------------
 * With a cache that does not hold every expert, about one choice a layer is a miss on Qwen4-35B-A3B
 * (cache 165 of 256 a layer, 88% of the choices hits): a window would stop at almost every layer, and the
 * misses' reads (about 0.8 ms an expert from the SSD) cost as much as the GPU's work. Here a layer's experts
 * are guessed early and the guessed ones the cache lacks are read while the GPU runs the layer's trunk: at
 * the start of layer i the GPU reads the streams as the MoE will (the MoE's HC read of the streams before
 * the attention) and routes them by the layer's router (q38_route's guess: the K largest logits; on the
 * real model 79% of the choices and two in three of the misses). The CPU, woken by the end of that batch
 * (a mark), reads the guessed experts its cache lacks into slots of the layer's cache (q38m_prefetch: the
 * GPU's trunk reads none of them), and only then encodes the layer's route (q38_route, every choice in the
 * table or the gate) and experts by the table, the next layer's guess and trunk behind them. A choice
 * still missing stops the step there (the gate); the CPU takes that layer's experts as a step that waits
 * does and goes on. The batches, the CPU a layer ahead of the GPU:
 *   [P_0] [Q_0] | [R_0 P_1] [Q_1] | [R_1 P_2] [Q_2] | ... | [R_L-1 tail]
 * P_i: the last layer's MoE applied, the PLE, the guess of layer i (a mark after it); Q_i: the rest of the
 * trunk, the router and the shared expert; R_i: the route and the experts.
 * Measured on Qwen4-35B-A3B (cache 165 a layer, 128 tokens): 85% of the layers run ahead, 5.8 stops a step,
 * 19 experts a step read ahead (75% of them routed to); but the GPU's own time a step grows from 29.3 to
 * 35.9 ms (the guesses, the routes, the stops' layers again) and a stop costs 1.5 ms, so a step is 52 to
 * 54 ms against the waiting step's 54 to 56: no faster. Off unless asked (Q38_METAL_AHEAD=1). */

/* Layer `layer`'s guessed experts the cache does not hold, read into slots of its cache now (the GPU
 * reads none of the layer's slots before its route, which the CPU encodes after this): the least recently
 * used slot not guessed, or a new slot whose buffer an already resident heap holds (a heap made now would
 * be resident only for the batches committed after it, and the trunk's are in flight). Not counted as the
 * cache's misses until routed to (q38m_pf_note). */
static void q38m_prefetch(Model *m, int layer, int n) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    const int K = c->topk, E = c->experts;
    LCache *lc = &m->cache[layer];
    q38_cache_grow_ok(lc);   /* low RAM freezes the cap first, as a load would */
    if (lc->cap <= K) return;
    const int *gi = (const int *)q36_tensor_data(g->gidv[layer]);
    uint8_t *prot = g->pf_prot, *pf = g->pf + (size_t)layer * E;
    memset(prot, 0, (size_t)lc->cap);
    int want[16 * Q38_SPEC_ROWS], nw = 0;
    for (int p = 0; p < n * g->guess_k; p++) {
        int e = gi[p];
        if (e < 0 || e >= E) continue;
        int si = lc->by_expert[e];
        if (si >= 0) { prot[si] = 1; continue; }
        int dup = 0;
        for (int j = 0; j < nw; j++) dup |= want[j] == e;
        if (!dup) want[nw++] = e;
    }
    if (!nw) return;
    double t0 = now_s();
    Slot *slot[16 * Q38_SPEC_ROWS];
    int ns = 0;
    const gguf_tensor *ggt[3];
    q38_gg_expert_tensors(m, layer, ggt);
    size_t sb = 0;   /* a slot's bytes (gate | up | down, q38m_slot_storage) */
    for (int k = 0; k < 3; k++)
        sb += (size_t)q36_gq_row_bytes(ggt[k]->type, k < 2 ? c->hidden : c->inter) * (k < 2 ? c->inter : c->hidden);
    for (int j = 0; j < nw; j++) {
        Slot *sl;
        if (lc->n < lc->cap) {   /* a new slot: its buffer from a heap already resident, else none read ahead */
            if (!q36_pool_room(sb)) { g->pf_skipped++; break; }
            sl = &lc->slots[lc->n];
            sl->eid = -1;
            q38m_slot_storage(m, ggt, sl);
            if (!sl->mtl) { g->pf_skipped++; break; }
            lc->n++;
        } else {
            int v;
            while ((v = q38_victim(lc, layer, prot)) >= 0 && !lc->slots[v].mtl) prot[v] = 1;
            if (v < 0) break;
            sl = &lc->slots[v];
            if (sl->eid >= 0) { lc->by_expert[sl->eid] = -1; pf[sl->eid] = 0; }
            sl->eid = -1;
        }
        prot[sl - lc->slots] = 1;
        slot[ns++] = sl;
    }
    if (ns > 1 && q38_read_split()) {
        #pragma omp parallel for schedule(static)
        for (int jk = 0; jk < 3 * ns; jk++) q38_gg_read_expert_k(m, ggt, want[jk / 3], slot[jk / 3], jk % 3);
    } else if (ns > 1) {
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < ns; j++) q38_gg_read_expert(m, ggt, want[j], slot[j]);
    } else if (ns == 1) q38_gg_read_expert(m, ggt, want[0], slot[0]);
    for (int j = 0; j < ns; j++) {
        slot[j]->eid = want[j];
        slot[j]->used = ++m->clock;
        lc->by_expert[want[j]] = (int)(slot[j] - lc->slots);
        pf[want[j]] = 1;
    }
    m->expert_weight_reads += (uint64_t)ns * 3;
    g->pf_loads += (unsigned long long)ns;
    g->t_pf += now_s() - t0;
}

/* P_i: the last layer's MoE applied (pending, its gates w), the PLE, and layer i's guess (its MoE read of the
 * streams before the trunk, its router, the K largest logits) */
static int q38m_pipe_p(Model *m, int i, int n, int ns, int pending, q36_tensor *w) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i];
    int ok = !pending || q38m_moe_apply(m, pending, w, n);
    if (ok && i == c->ple_layer) ok = q38m_ple(m, n, ns);
    return ok && q38m_gr_read_to(m, &L->mg, NULL, n, g->gmixed) && q38m_mm(g->glg, g->gmixed, &L->router, n) &&
           q38k_route(g->gidv[i], NULL, g->glg, NULL, NULL, n, c->experts, g->guess_k, c->norm_topk, 0, i, 1);
}

/* Q_i: the trunk after the HC read for the attention: attention or DeltaNet, the MoE's HC read, the router and
 * the shared expert (the layer's block keys and QSA counts kept before it, for a stop) */
static int q38m_pipe_q(Model *m, int i, int n, int pos0, int ns) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c; Q38mLayer *L = &g->L[i];
    g->pk_at[i] = g->pk_valid[i];
    g->qsa_at[2 * i] = g->qsa_layers; g->qsa_at[2 * i + 1] = g->qsa_prompt;
    return q38m_gr_read(m, &L->ag, g->inja, n) &&
           (c->is_attn[i] ? q38m_attention(m, i, n, pos0) : q38m_deltanet(m, i, n, ns)) &&
           q38k_hc_apply(g->hyper, g->inja, g->blk, NULL, NULL, n, c->hc_count, c->hidden) &&
           q38m_gr_read(m, &L->mg, g->injm, n) && q38m_mm(g->lg, g->mixed, &L->router, n) && q38m_shared(m, i, n);
}

/* R_i: the route of layer i (the gate on a choice not in the table) and its experts by the table */
static int q38m_pipe_r(Model *m, int i, int n) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    const int E = c->experts, K = c->topk;
    return q38k_route(g->aidv[i], g->agv[i], g->lg, g->present, q36_gpu_gate(), n, E, K, c->norm_topk, i * E, i, 0) &&
           q36_expert_gate_up_gq_tab(g->eh, g->mixed, g->aidv[i], g->tab, g->present, q36_gpu_gate(), g->factors, i * E, E,
                                     n, c->hidden, c->inter, K, &g->et[i]) &&
           q36_expert_down_gq_tab(g->ey, g->eh, g->aidv[i], g->tab, g->present, q36_gpu_gate(), g->factors, i * E, E, n,
                                  c->hidden, c->inter, K, &g->et[i]);
}

/* A mark (a flush), and a flush, their batches timed with Q38_METAL_PROFILE (the GPU's own time a step) */
static int q38m_pmark(void) {
    if (g_q38m.profile && !q36_gpu_flush_timed(&g_q38m.gpu_ms)) return 0;
    return q36_gpu_mark();
}
static int q38m_pflush(void) { return g_q38m.profile ? q36_gpu_flush_timed(&g_q38m.gpu_ms) : q36_gpu_flush(); }

/* A forward of n <= 8 rows, layer by layer with the layers' experts read ahead (above). The GPU idle on entry
 * and at the end. 1 done, 0 the GPU failed or a kernel refused. */
static int q38m_pipe(Model *m, int n, int pos0, int ns, int nl, double *t_wait, double *t_moe) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    const int layers = c->layers;
    uint32_t *gate = (uint32_t *)q36_tensor_data(q36_gpu_gate());
    q36_tensor *view = NULL;
    int pending = 0, i0 = 0;   /* the MoE P_i0 applies; the layer the run starts at (after a stop: the next) */
    q36_tensor *pw = g->ew;
    g->pipe_fw++;
    gate[0] = gate[1] = 0;
    q36_gpu_gate_scope(1);
    int ok = q38m_pipe_p(m, 0, n, ns, 0, pw) && (g->pmark[0] = q38m_pmark()) != 0 && q38m_pipe_q(m, 0, n, pos0, ns) &&
             q38m_pflush();
    for (int i = 0; ok && i <= layers; i++) {
        /* P_i done (layer i's guess; R_i-1 before it), or at i = layers the tail */
        double tw = now_s();
        ok = q36_gpu_wait_mark(g->pmark[i]);
        double tm = now_s();
        *t_wait += tm - tw;
        if (i < layers) g->t_gwait += tm - tw; else g->t_pend += tm - tw;
        if (!ok) break;
        if (gate[0]) {
            /* R_i-1 stopped the step: layer i-1's trunk, router and shared expert ran, a choice is not cached. What
             * followed did nothing (layer i's block keys and QSA counts as before it). Its experts as a step that
             * waits takes them, then layer i's guess and trunk again. */
            int missed = (int)gate[1];
            q36_gpu_gate_scope(0);
            ok = q36_gpu_sync();
            *t_wait += now_s() - tm;
            tm = now_s();
            if (!ok || missed != i - 1 || i - 1 < i0) {
                fprintf(stderr, "[qwen38-metal] Q38_METAL_AHEAD: the gate names layer %d after layer %d's route\n", missed, i - 1);
                ok = 0;
                break;
            }
            g->ahead_stops++;
            if (i < layers) {
                g->pk_valid[i] = g->pk_at[i];
                g->qsa_layers = g->qsa_at[2 * i]; g->qsa_prompt = g->qsa_at[2 * i + 1];
            }
            gate[0] = gate[1] = 0;
            int on_gpu = q38m_experts(m, missed, n, 0);
            if (on_gpu < 0) { ok = 0; break; }
            q38m_pf_note(m, missed, g->eidx, n * c->topk);
            if (on_gpu) {
                g->moe_gpu++;
                pending = 2; pw = g->ew;
            } else {   /* the GPU idle: the CPU may take any slot */
                q38_moe_ex(m, &m->L[missed], missed, (const float *)q36_tensor_data(g->mixed), n, g->host_routed,
                           (const float *)q36_tensor_data(g->lg), 1);
                memcpy(q36_tensor_data(g->routed), g->host_routed, (size_t)n * c->hidden * sizeof(float));
                g->moe_cpu++;
                pending = 1;
            }
            g->t_pstop += now_s() - tm;
            *t_moe += now_s() - tm;
            q36_tensor_free(view); view = NULL;
            if (i == layers) {   /* the tail */
                ok = q38m_tail(m, n, nl, pending, pw, &view) && (g->pmark[layers] = q38m_pmark()) != 0;
            } else {
                q36_gpu_gate_scope(1);
                ok = q38m_pipe_p(m, i, n, ns, pending, pw) && (g->pmark[i] = q38m_pmark()) != 0 &&
                     q38m_pipe_q(m, i, n, pos0, ns) && q38m_pflush();
            }
            i0 = i;
            i--;   /* wait for P_i again (or the tail) */
            continue;
        }
        q36_gpu_gate_scope(0);
        if (i > i0 && !q38m_ahead_books(m, i - 1, n)) {
            fprintf(stderr, "[qwen38-metal] Q38_METAL_AHEAD: layer %d chose an expert its cache does not hold\n", i - 1);
            ok = 0;
            break;
        }
        if (i > i0) { g->moe_gpu++; g->ahead_layers++; }
        if (i == layers) break;   /* the tail ran */
        q38m_prefetch(m, i, n);
        q38m_table_sync(m, i, i + 1);
        *t_moe += now_s() - tm;
        double te = now_s();
        q36_gpu_gate_scope(1);
        ok = q38m_pipe_r(m, i, n);
        if (ok && i + 1 < layers)
            ok = q38m_pipe_p(m, i + 1, n, ns, 2, g->agv[i]) && (g->pmark[i + 1] = q38m_pmark()) != 0 &&
                 q38m_pipe_q(m, i + 1, n, pos0, ns) && q38m_pflush();
        else if (ok)
            ok = q38m_tail(m, n, nl, 2, g->agv[i], &view) && (g->pmark[layers] = q38m_pmark()) != 0;
        g->t_penc += now_s() - te;
    }
    q36_gpu_gate_scope(0);
    double tw = now_s();
    ok = q36_gpu_sync() && ok;
    *t_wait += now_s() - tw;
    q36_tensor_free(view);
    const char *bare = q36_gpu_gate_violation();
    if (bare && g->ahead) {   /* encoded where a miss could have run it: the steps wait from here on */
        fprintf(stderr, "[qwen38-metal] Q38_METAL_AHEAD: off, the kernel %s has no gate\n", bare);
        g->ahead = 0;
    }
    return ok;
}

/* The forward's rows s0 .. s0 + n - 1 (positions pos_base + s0 ..) through every layer on the GPU;
 * with nl > 0 the final mixer and lm_head of its last nl rows into g->logits. ns: the verify's rows
 * whose state is copied. The GPU idle at the end. 1 done, 0 a kernel refused or the GPU failed. */
static int q38m_rows(Model *m, const int *ids, int s0, int n, int pos_base, int nl, int ns, double *t_wait,
                     double *t_moe) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int half = c->rotary_dim / 2, pos0 = pos_base + s0;
    int timed = g->profile && n == 1;
    if (half) {   /* q38_rope's angles: theta^(2i / rotary_dim), the same powf, cosf and sinf */
        float *rot = q36_tensor_data(g->rot);
        for (int r = 0; r < n; r++)
            for (int k = 0; k < half; k++) {
                float ang = (float)(pos0 + r) / powf(c->theta, (float)(2 * k) / c->rotary_dim);
                rot[((size_t)r * half + k) * 2] = cosf(ang); rot[((size_t)r * half + k) * 2 + 1] = sinf(ang);
            }
    }
    if (c->ple_layer >= 0) q38m_ple_rows(m, ids, s0, n, q36_tensor_data(g->emb));
    /* no q36_gpu_keepalive: measured on an M1 Max, its dispatches beside these batches took the GPU's own
     * time of a step from 24 to 42 ms */
    int ok = 1, pending = 0, tail = 0;   /* the last layer's routed experts: 1 in g->routed (the CPU's), 2 in g->ey (the GPU's) */
    q36_tensor *pw = g->ew;               /* their gates (2) */
    int ahead = g->ahead && n <= Q38_SPEC_ROWS;
    if (ahead) {   /* a cache short of a layer's experts: pipelined (asked), windows (asked) or waiting */
        int whole = 1;
        for (int i = 0; whole && i < c->layers; i++) whole = m->cache[i].cap >= c->experts;
        if (!whole && g->pipe == 1) {
            g->ahead_fw++;
            return q38m_pipe(m, n, pos0, ns, nl, t_wait, t_moe);
        }
        if (!whole && !g->pipe) ahead = 0;
    }
    if (ahead) g->ahead_fw++;
    for (int i = 0; i < c->layers && ok;) {
        if (ahead && g->ahead) {
            int next = q38m_ahead_window(m, i, q38m_ahead_end(i, c->layers), n, pos0, ns, nl, &pending, &pw, &tail,
                                         t_wait, t_moe);
            if (next < 0) { ok = 0; break; }
            i = next;
            continue;
        }
        Layer *l = &m->L[i];
        ok = q38m_trunk(m, i, n, pos0, ns, pending, pw);
        /* a prompt's rows routed on the GPU (q38_route_row's bits), the CPU reading the choices */
        int gpu_routed = g->experts_on && g->route_rows > 0 && n >= g->route_rows && c->experts <= 512 && c->topk <= 8;
        if (ok && gpu_routed)
            ok = q38k_route(g->rids, g->ew, g->lg, NULL, NULL, n, c->experts, c->topk, c->norm_topk, 0, i, 0);
        if (ok && timed) ok = q36_gpu_flush_timed(&g->gpu_ms);
        int mark = ok ? q36_gpu_mark() : 0;   /* the GPU runs up to the router's logits */
        /* the shared expert and its gate while the CPU computes the routed experts */
        ok = mark && q38m_shared(m, i, n) && (timed ? q36_gpu_flush_timed(&g->gpu_ms) : q36_gpu_flush());
        double tw = now_s();
        ok = ok && q36_gpu_wait_mark(mark);
        double tm = now_s();
        *t_wait += tm - tw;
        if (!ok) break;
        int on_gpu = g->experts_on ? q38m_experts(m, i, n, gpu_routed) : 0;
        if (on_gpu < 0) { ok = 0; break; }
        if (on_gpu) {
            g->moe_gpu++;
            pending = 2; pw = g->ew;
        } else {   /* the GPU idle: the CPU may take any slot */
            q38_moe_ex(m, l, i, (const float *)q36_tensor_data(g->mixed), n, g->host_routed,
                       (const float *)q36_tensor_data(g->lg), 1);
            memcpy(q36_tensor_data(g->routed), g->host_routed, (size_t)n * c->hidden * sizeof(float));
            if (g->experts_on) g->moe_cpu++;
            pending = 1;
        }
        *t_moe += now_s() - tm;
        i++;
    }
    if (tail) return ok;   /* the last window ran the tail; the GPU is idle */
    q36_tensor *view = NULL;
    ok = ok && q38m_tail(m, n, nl, pending, pw, &view);
    if (ok && timed) ok = q36_gpu_flush_timed(&g->gpu_ms);
    double tw = now_s();
    ok = q36_gpu_sync() && ok;
    *t_wait += now_s() - tw;
    q36_tensor_free(view);
    return ok;
}

/* ---- a prompt layer by layer (q38m_rows_lm) ----------------------------------------------
 * A prompt in segments runs every layer on a segment's rows before the next segment: each layer's experts
 * are found (and its misses read from the file) once a segment. Layer by layer instead, every segment of a
 * chunk of the prompt (Q38_METAL_LAYER_ROWS rows) goes through a layer before the next layer starts: the
 * segments' trunks one after the other (their DeltaNet, PLE and KV rows carried from one to the next, as
 * between segments), the chunk's rows routed at once, one wait, the layer's experts found and loaded once
 * for all of them (q38m_experts on the chunk's rows: groups of half the cache where the cache holds fewer
 * than the chunk chose), their products, and the next layer. A segment's rows get the same kernels on the
 * same rows as in segments; only the experts' products run on more rows a call (a choice's bits do not
 * depend on the others in exact mode). What the segments share lives for the chunk: the MoE's input, its
 * pending outputs (topk rows of hidden a row: 64 KiB a row on Qwen4-35B-A3B) and gates, the shared expert's
 * output, the router's logits, the n-gram rows and the angles (q38m_rows_reserve's prows); the streams are
 * the host's own (q38m_hyper_alloc, wrapped), else the chunk's in a buffer. A segment's kernels read and
 * write views of them (q38m_seg_bind). */
enum { Q38M_SV = 11 };
/* the fields a segment's views stand in for, and their floats a row */
static void q38m_seg_fields(Model *m, q36_tensor **f[Q38M_SV], size_t per[Q38M_SV]) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    q36_tensor **ff[Q38M_SV] = {&g->hyper, &g->mixed, &g->injm, &g->lg, &g->ds, &g->sgd, &g->ew, &g->ey, &g->emb,
                                &g->rot, &g->routed};
    size_t pp[Q38M_SV] = {(size_t)c->hc_width, (size_t)c->hidden, (size_t)c->hc_count, (size_t)c->experts,
                          (size_t)c->hidden, 1, (size_t)c->topk, (size_t)c->topk * c->hidden,
                          (size_t)(c->ple_dim > 0 ? c->ple_dim : 1), (size_t)(c->rotary_dim > 0 ? c->rotary_dim : 2),
                          (size_t)c->hidden};
    memcpy(f, ff, sizeof ff);
    memcpy(per, pp, sizeof pp);
}
/* segment k's views (sv[k * Q38M_SV + j]) bound in place of the tensors, or the tensors back (k < 0: orig) */
static void q38m_seg_bind(Model *m, q36_tensor **orig, q36_tensor **sv, int k) {
    q36_tensor **f[Q38M_SV]; size_t per[Q38M_SV];
    q38m_seg_fields(m, f, per);
    for (int j = 0; j < Q38M_SV; j++) *f[j] = k < 0 ? orig[j] : sv[(size_t)k * Q38M_SV + j];
}

/* The forward's rows s0 .. s0 + n - 1 (a prompt's chunk: n > the segment's rows) layer by layer, in segments of
 * seg_rows; hyp: the chunk's streams (n rows, in and out). With nl > 0 the final mixer and lm_head of its last
 * nl rows into g->logits. The GPU idle at the end. 1 done, 0 a kernel refused or the GPU failed, 2 stopped by a
 * served prompt's STOP between two layers (the state partway: the caller puts it back). */
static int q38m_rows_lm(Model *m, const int *ids, int s0, int n, int pos_base, int nl, q36_tensor *hyp, double *t_wait,
                        double *t_moe) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    int seg = g->seg_rows, nseg = (n + seg - 1) / seg, half = c->rotary_dim / 2, pos0 = pos_base + s0;
    if (half) {   /* q38_rope's angles of every row of the chunk */
        float *rot = q36_tensor_data(g->rot);
        for (int r = 0; r < n; r++)
            for (int k = 0; k < half; k++) {
                float ang = (float)(pos0 + r) / powf(c->theta, (float)(2 * k) / c->rotary_dim);
                rot[((size_t)r * half + k) * 2] = cosf(ang); rot[((size_t)r * half + k) * 2 + 1] = sinf(ang);
            }
    }
    if (c->ple_layer >= 0) q38m_ple_rows(m, ids, s0, n, q36_tensor_data(g->emb));
    q36_tensor **f[Q38M_SV], *base[Q38M_SV], *orig[Q38M_SV];   /* the views' bases; the tensors as they were */
    size_t per[Q38M_SV];
    q38m_seg_fields(m, f, per);
    for (int j = 0; j < Q38M_SV; j++) base[j] = orig[j] = *f[j];
    base[0] = hyp;
    q36_tensor **sv = (q36_tensor **)calloc((size_t)nseg * Q38M_SV, sizeof(q36_tensor *));
    int ok = sv != NULL, stopped = 0;
    for (int k = 0; ok && k < nseg; k++) {
        int nk = n - k * seg < seg ? n - k * seg : seg;
        for (int j = 0; ok && j < Q38M_SV; j++)
            ok = (sv[(size_t)k * Q38M_SV + j] = q36_tensor_view(base[j], (size_t)k * seg * per[j] * 4,
                                                                (size_t)nk * per[j] * 4)) != NULL;
    }
    int pending = 0;   /* the last layer's routed experts: 1 in routed (the CPU's), 2 in ey (the GPU's), gates in ew */
    int gpu_routed = g->route_rows > 0 && n >= g->route_rows && c->experts <= 512 && c->topk <= 8;
    for (int i = 0; ok && i < c->layers; i++) {
        if (i && coli_prompt_break()) { stopped = 1; break; }   /* a served prompt's STOP, between two layers */
        for (int k = 0; ok && k < nseg; k++) {
            int nk = n - k * seg < seg ? n - k * seg : seg;
            q38m_seg_bind(m, orig, sv, k);
            ok = q38m_trunk(m, i, nk, pos0 + k * seg, 0, pending, g->ew);
        }
        q38m_seg_bind(m, orig, sv, -1);
        if (ok && gpu_routed)
            ok = q38k_route(g->rids, g->ew, g->lg, NULL, NULL, n, c->experts, c->topk, c->norm_topk, 0, i, 0);
        int mark = ok ? q36_gpu_mark() : 0;   /* the GPU runs up to the routers' logits */
        ok = mark != 0;
        for (int k = 0; ok && k < nseg; k++) {   /* the shared expert while the CPU finds the routed ones */
            q38m_seg_bind(m, orig, sv, k);
            ok = q38m_shared(m, i, n - k * seg < seg ? n - k * seg : seg);
        }
        q38m_seg_bind(m, orig, sv, -1);
        ok = ok && q36_gpu_flush();
        double tw = now_s();
        ok = ok && q36_gpu_wait_mark(mark);
        double tm = now_s();
        *t_wait += tm - tw;
        if (!ok) break;
        int on_gpu = q38m_experts(m, i, n, gpu_routed);
        if (on_gpu < 0) { ok = 0; break; }
        if (on_gpu) {
            g->moe_gpu++;
            pending = 2;
        } else {   /* the GPU idle: the CPU may take any slot */
            q38_moe_ex(m, &m->L[i], i, (const float *)q36_tensor_data(g->mixed), n, g->host_routed,
                       (const float *)q36_tensor_data(g->lg), 1);
            memcpy(q36_tensor_data(g->routed), g->host_routed, (size_t)n * c->hidden * sizeof(float));
            g->moe_cpu++;
            pending = 1;
        }
        *t_moe += now_s() - tm;
    }
    q36_tensor *view = NULL;
    for (int k = 0; ok && !stopped && k < nseg; k++) {   /* the last layer's MoE; the head on the last segment */
        q38m_seg_bind(m, orig, sv, k);
        ok = q38m_tail(m, n - k * seg < seg ? n - k * seg : seg, k == nseg - 1 ? nl : 0, pending, g->ew, &view);
    }
    q38m_seg_bind(m, orig, sv, -1);
    double tw = now_s();
    ok = q36_gpu_sync() && ok;
    *t_wait += now_s() - tw;
    q36_tensor_free(view);
    for (size_t k = 0; sv && k < (size_t)nseg * Q38M_SV; k++) q36_tensor_free(sv[k]);
    free(sv);
    g->lm_chunks++; g->lm_segments += (unsigned long long)nseg;
    return !ok ? 0 : stopped ? 2 : 1;
}

/* The forward of ids[0..S) at pos_base on the GPU: 1 done (the last nlogits rows' logits in logit,
 * every row's final streams in hyper_h with want_streams), 0 declined with nothing changed (or
 * stopped by a served prompt's STOP between two segments: the CPU's loop sees it next). hyper_h
 * holds the embeddings' streams on entry. echo: the read-out wants every row's logits. */
static int q38m_forward(Model *m, const int *ids, int S, int pos_base, int nlogits, float *hyper_h,
                        int want_streams, float *logit, int echo) {
    Q38Metal *g = &g_q38m;
    if (!g->on) return 0;
    Cfg *c = &m->c;
    int ns = m->snap_rows > 0 ? m->snap_rows : 0, verify = ns > 0, prompt = S > 1 && !verify;
    int seg = S < g->seg_rows ? S : g->seg_rows, last = S - (S - 1) / seg * seg;   /* the last segment's rows */
    /* a prompt of more than a segment layer by layer (q38m_rows_lm), in chunks of a whole number of segments */
    int chunk = seg, lm = g->lm_rows / g->seg_rows * g->seg_rows;
    if (prompt && g->experts_on && lm > g->seg_rows && S > g->seg_rows) chunk = S < lm ? S : lm;
    int W = c->hc_width;
    q36_tensor *hw = NULL;   /* the host's streams, wrapped (q38m_hyper_alloc's) */
    int decline = g->failed || S < 1 || nlogits < 1 || nlogits > Q38_SPEC_ROWS || nlogits > last ||
                  pos_base + S > m->kv_cap || m->mux_rows || m->mpos || m->vis_map || echo ||
                  (prompt && !g->prompts) || (verify && (!g->verifies || ns > Q38_SPEC_SNAPS || ns >= S || S > seg));
    if (!decline && S == 1 && !verify && g->decline_every > 0 && ++g->decode_asked % (unsigned)g->decline_every == 0)
        decline = 1;
    if (!decline && chunk > seg && !g->no_wrap && hyper_h == g->hyper_own && g->hyper_own_n >= (size_t)S * W)
        hw = q36_tensor_wrap(hyper_h, q38m_kv_bytes((int64_t)S * W));
    int rows = seg > Q38_SPEC_ROWS ? seg : Q38_SPEC_ROWS;   /* a prompt's, or back to a verify's */
    if (!decline && !q38m_rows_reserve(m, rows, chunk > seg ? chunk : rows, chunk > seg && !hw ? chunk : rows)) {
        fprintf(stderr, "[qwen38-metal] out of GPU memory for %d rows: the CPU runs the forward at %d\n", chunk, pos_base);
        if (!q38m_rows_reserve(m, Q38_SPEC_ROWS, Q38_SPEC_ROWS, Q38_SPEC_ROWS)) g->failed = 1;
        decline = 1;
    }
    if (!decline && verify && !q38m_snaps(m, ns)) {
        fprintf(stderr, "[qwen38-metal] out of GPU memory for a verify's copies: the CPU runs it\n");
        decline = 1;
    }
    double tb = now_s();
    if (!decline && !q38m_bind(m, (pos_base + S) / c->idx_ratio)) {
        fprintf(stderr, "[qwen38-metal] out of GPU memory for the KV rows at position %d: the CPU runs the forward\n", pos_base);
        decline = 1;
    }
    if (decline) { q36_tensor_free(hw); g->declined++; return 0; }
    int KVH = c->kv_heads, D = c->head_dim, ID = c->idx_dim, cap = m->kv_cap;
    double t0 = now_s(), tw = 0, tm = 0;
    tb = t0 - tb;
    Q36WaitStats ws0;
    q36_gpu_wait_stats(&ws0);
    q38m_push(m, pos_base);
    double tp = now_s() - t0;
    int ok = 1, stopped = 0;
    g->snap_valid = 0;
    g->in_prompt = prompt;
    for (int s0 = 0; ok && s0 < S; s0 += chunk) {
        int n = S - s0 < chunk ? S - s0 : chunk;
        if (s0 && coli_prompt_break()) { stopped = 1; break; }   /* a served prompt's STOP, between two segments */
        if (!hw) memcpy(q36_tensor_data(g->hyper), hyper_h + (size_t)s0 * W, (size_t)n * W * sizeof(float));
        if (n > seg) {   /* layer by layer */
            q36_tensor *hyp = hw ? q36_tensor_view(hw, (size_t)s0 * W * 4, (size_t)n * W * 4) : g->hyper;
            int r = hyp ? q38m_rows_lm(m, ids, s0, n, pos_base, s0 + n == S ? nlogits : 0, hyp, &tw, &tm) : 0;
            if (hw) q36_tensor_free(hyp);
            if (r == 2) { stopped = 1; break; }
            ok = r == 1;
            g->segments += (unsigned long long)((n + seg - 1) / seg);
        } else {
            ok = q38m_rows(m, ids, s0, n, pos_base, s0 + n == S ? nlogits : 0, ns, &tw, &tm);
            g->segments += prompt;
        }
        if (ok && want_streams && !hw)
            memcpy(hyper_h + (size_t)s0 * W, q36_tensor_data(g->hyper), (size_t)n * W * sizeof(float));
    }
    if (hw) { g->lm_wrapped++; q36_tensor_free(hw); }
    if (!ok) {
        /* a kernel refused or the GPU failed partway: the state is neither the host's nor whole.
         * Nothing here can be replayed, so the run stops rather than continue from a wrong state. */
        fprintf(stderr, "[qwen38-metal] the GPU forward of %d rows at position %d failed; stopping (COLI_METAL=0 runs "
                        "the CPU)\n", S, pos_base);
        exit(1);
    }
    int done = stopped ? 0 : S;   /* the rows the GPU ran (a stop: the CPU puts the state back) */
    if (!stopped) memcpy(logit, q36_tensor_data(g->logits), (size_t)nlogits * c->vocab * sizeof(float));
    /* a mirror's rows to the host's K, V and index keys (wrapped: the GPU wrote the host's): the CPU's
     * attention reads them on its next forwards */
    for (int i = 0; i < c->layers; i++) {
        if (!c->is_attn[i]) continue;
        Q38mLayer *L = &g->L[i];
        if (!L->wrapped && done) {
            const float *kc = q36_tensor_data(L->kc), *vc = q36_tensor_data(L->vc);
            for (int h = 0; h < KVH; h++) {
                size_t at = ((size_t)h * cap + pos_base) * D;
                memcpy(m->K[i] + at, kc + at, (size_t)done * D * 4);
                memcpy(m->V[i] + at, vc + at, (size_t)done * D * 4);
            }
            memcpy(m->IK[i] + (size_t)pos_base * ID, (const float *)q36_tensor_data(L->ikc) + (size_t)pos_base * ID,
                   (size_t)done * ID * 4);
        }
        g->kv_valid[i] = pos_base + done;
    }
    g->dn_where = Q38M_DEV; g->host_zero = 0;
    g->snap_valid = stopped ? 0 : ns;
    if (stopped) { q38m_stale_from(m, pos_base); g->declined++; return 0; }
    g->steps++;
    double dt = now_s() - t0;
    if (prompt) {
        g->prompt_n++; g->prompt_rows += (unsigned long long)S;
        g->t_prompt += dt; g->t_pwait += tw; g->t_pmoe += tm;
        if (g->profile)
            fprintf(stderr, "[qwen38-metal] prompt of %d rows at %d: %.2f s (%.1f rows/s), of which %.2f s waiting on the "
                            "GPU and %.2f s the experts' choice and loads\n", S, pos_base, dt, S / dt, tw, tm);
    } else if (verify) g->verify_n++;
    else {
        g->t_step += dt; g->t_wait += tw; g->t_moe += tm;
        if (g->profile) {
            if (g->step_n == g->step_cap) {
                int sc = g->step_cap ? 2 * g->step_cap : 256;
                float *t = (float *)realloc(g->step_ms, (size_t)sc * sizeof(float));
                if (t) g->step_ms = t, g->step_cap = sc;
            }
            if (g->step_n < g->step_cap) g->step_ms[g->step_n++] = (float)(1e3 * dt);
            if (g->step_n <= 3) {   /* the first steps in parts (QWEN36_WAIT_STATS=1: the batches' own times) */
                Q36WaitStats ws1;
                q36_gpu_wait_stats(&ws1);
                fprintf(stderr, "[qwen38-metal] decode step %d at %d: %.1f ms: binding %.1f, the host's state up %.1f, "
                                "waiting on the GPU %.1f, the experts' choice and loads %.1f; the batches: %llu, on the GPU "
                                "%.1f ms, in the kernel's scheduling %.1f ms\n",
                        g->step_n, pos_base, 1e3 * dt, 1e3 * tb, 1e3 * tp, 1e3 * tw, 1e3 * tm, ws1.batches - ws0.batches,
                        1e3 * (ws1.gpu_s - ws0.gpu_s), 1e3 * (ws1.kernel_s - ws0.kernel_s));
            }
        }
    }
    return 1;
}
/* ---- the MTP head (q38m_mtp_rows) --------------------------------------------------------
 * qwen38_core.h's q38_mtp_rows and q38_mtp_draft_more on the GPU, as the Vulkan chain's q38c_mtp_rows: row s
 * pairs the model's four streams (streams, row s) with the token next[s], at head row pos_base + s. Its input:
 * the token's embedding (the host's row) normed (pre_fc_norm_embedding) and through fc_embedding, added to each
 * stream normed (pre_fc_norm_hidden: a norm per stream, or one over the four, Q38_MTP_WIRING) and through
 * fc_hidden (q38k_hc_apply with inject weights of 1: the CPU's sum, one rounding); its layer: q38m_trunk at index
 * c.layers (the HC reads and applies, the attention with its own KV rows and QSA's selection past the budget,
 * the router), the shared expert, the routed experts from its own cache's slots (q38m_experts: the CPU finds
 * and loads them, the GPU multiplies), their sum in the HC apply; with `logit` the last row's mixer
 * (mtp.hyper_connection_mixer) and lm_head over the whole vocabulary (the CPU picks the draft); with `hidden`
 * the last row's streams. settle: settled pairs (m->mtp_len moves), else a deeper draft's tail row, which the
 * settled pair at that row overwrites later: every pass makes the block keys from pos_base on again. The rows
 * in segments of Q38_METAL_PROMPT_ROWS (a prompt's pairs). The head's KV rows are the host's (wrapped) or a
 * mirror written back after each segment, so the CPU can take any pass (q38m_mtp_host). 0: not here (the CPU
 * runs it). */
static void q38_embed_row(Model *m, int id, int abs_pos, float *out);   /* qwen38_core.h */
static void q38m_mtp_host(Model *m, int pos) {
    Q38Metal *g = &g_q38m; int L = m->c.layers, R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    if (!g->on || !g->mtp_on || !m->mtp) return;
    if (g->kv_valid[L] > pos) g->kv_valid[L] = pos;
    if (g->pk_valid[L] > pos / R) g->pk_valid[L] = pos / R;
    g->mtp_host++;
}

static int q38m_mtp_rows(Model *m, const float *streams, const int *next, int S, int pos_base, float *logit,
                         float *hidden, int settle) {
    Q38Metal *g = &g_q38m; Cfg *c = &m->c;
    if (!g->on || !g->mtp_on || g->failed || !m->mtp || S < 1 || pos_base + S > m->kv_cap || m->mux_rows || m->mpos ||
        m->vis_map) return 0;
    const int L = c->layers, H = c->hidden, W = c->hc_width, C = c->hc_count, E = c->experts, K = c->topk;
    const int R = c->idx_ratio > 0 ? c->idx_ratio : 1, half = c->rotary_dim / 2;
    int seg = S < g->seg_rows ? S : g->seg_rows, rows = seg > Q38_SPEC_ROWS ? seg : Q38_SPEC_ROWS;
    if (!q38m_rows_reserve(m, rows, rows, rows)) {
        fprintf(stderr, "[qwen38-metal] out of GPU memory for the MTP head's %d rows: the CPU runs them\n", seg);
        if (!q38m_rows_reserve(m, Q38_SPEC_ROWS, Q38_SPEC_ROWS, Q38_SPEC_ROWS)) g->failed = 1;
        return 0;
    }
    if (!q38m_bind(m, (pos_base + S) / R)) return 0;
    double t0 = now_s(), tw = 0, tm = 0;
    /* the rows from pos_base on are written now: the block keys of their blocks made again; a mirror's rows
     * before them from the host */
    if (g->pk_valid[L] > pos_base / R) g->pk_valid[L] = pos_base / R;
    if (g->kv_valid[L] > pos_base) g->kv_valid[L] = pos_base;
    q38m_kv_copy(m, L, g->kv_valid[L], pos_base, 1);
    g->kv_valid[L] = pos_base;
    unsigned long long qs = g->qsa_layers, qp = g->qsa_prompt;
    int was = g->in_prompt, ok = 1;
    g->in_prompt = 0;
    for (int base = 0; ok && base < S; base += seg) {
        int n = S - base < seg ? S - base : seg, pb = pos_base + base, last = base + n == S;
        if (half) {   /* q38_rope's angles at the head's rows (its RoPE base is the model's: q38m_mtp_start) */
            float *rot = q36_tensor_data(g->rot);
            for (int r = 0; r < n; r++)
                for (int k = 0; k < half; k++) {
                    float ang = (float)(pb + r) / powf(c->mtp_theta, (float)(2 * k) / c->rotary_dim);
                    rot[((size_t)r * half + k) * 2] = cosf(ang); rot[((size_t)r * half + k) * 2 + 1] = sinf(ang);
                }
        }
        float *ev = (float *)q36_tensor_data(g->val);
        for (int r = 0; r < n; r++) q38_embed_row(m, next[base + r], pb + r + 1, ev + (size_t)r * H);
        memcpy(q36_tensor_data(g->hyper), streams + (size_t)base * W, (size_t)n * W * sizeof(float));
        /* q38_mtp_input: fe = fc_embedding(norm(e)) in mixed, fc_hidden(norm(each stream)) in hyper, then + fe */
        ok = q38k_rmsnorm(g->blk, g->val, g->mne, n, H, H, H, H, 1, 0, c->eps) && q38m_mm(g->mixed, g->blk, &g->mfe, n) &&
             (m->mtp_wiring == Q38_MTP_WHOLE_NORM ? q38k_rmsnorm(g->hn, g->hyper, g->mnh, n, W, W, W, W, 1, 0, c->eps)
                                                   : q38k_rmsnorm(g->hn, g->hyper, g->mnh, n * C, H, H, H, H, C, 0, c->eps)) &&
             q38m_mm(g->hyper, g->hn, &g->mfh, n * C) && q38k_hc_apply(g->hyper, g->ones, g->mixed, NULL, NULL, n, C, H) &&
             q38m_trunk(m, L, n, pb, 0, 0, NULL);
        int gpu_routed = g->experts_on && !g->mtp_cpu_experts && g->route_rows > 0 && n >= g->route_rows && E <= 512 &&
                         K <= 8;
        if (ok && gpu_routed) ok = q38k_route(g->rids, g->ew, g->lg, NULL, NULL, n, E, K, c->norm_topk, 0, L, 0);
        int mark = ok ? q36_gpu_mark() : 0;   /* the GPU runs up to the router's logits */
        ok = mark && q38m_shared(m, L, n) && q36_gpu_flush();
        double tw0 = now_s();
        ok = ok && q36_gpu_wait_mark(mark);
        double tm0 = now_s();
        tw += tm0 - tw0;
        if (!ok) break;
        int pending, on_gpu = g->experts_on && !g->mtp_cpu_experts ? q38m_experts(m, L, n, gpu_routed) : 0;
        if (on_gpu < 0) { ok = 0; break; }
        if (on_gpu) { g->mtp_moe_gpu++; pending = 2; }
        else {   /* the GPU through the shared expert: the CPU may take any slot */
            ok = q36_gpu_sync();
            q38_moe_ex(m, &m->L[L], L, (const float *)q36_tensor_data(g->mixed), n, g->host_routed,
                       (const float *)q36_tensor_data(g->lg), 1);
            memcpy(q36_tensor_data(g->routed), g->host_routed, (size_t)n * H * sizeof(float));
            g->mtp_moe_cpu++;
            pending = 1;
        }
        tm += now_s() - tm0;
        q36_tensor *view = NULL;
        ok = ok && q38m_moe_apply(m, pending, g->ew, n);
        if (ok && last && logit)   /* the last row's mixer and lm_head */
            ok = q38m_gr_read_to(m, &g->mmix, NULL, n, g->mixed) &&
                 (view = q36_tensor_view(g->mixed, (size_t)(n - 1) * H * 4, (size_t)H * 4)) != NULL &&
                 q38m_mm(g->logits, view, &g->head, 1);
        tw0 = now_s();
        ok = q36_gpu_sync() && ok;
        tw += now_s() - tw0;
        q36_tensor_free(view);
        if (!ok) break;
        if (last && hidden) memcpy(hidden, (const float *)q36_tensor_data(g->hyper) + (size_t)(n - 1) * W, (size_t)W * 4);
        if (last && logit) memcpy(logit, q36_tensor_data(g->logits), (size_t)c->vocab * sizeof(float));
        q38m_kv_copy(m, L, pb, pb + n, 0);   /* a mirror's rows down: the CPU may run the next pass */
        g->kv_valid[L] = pb + n;
        if (settle) m->mtp_len = pb + n;
        g->mtp_rows += (unsigned long long)n;
    }
    g->mtp_qsa += g->qsa_layers - qs;   /* the head's rows are not the model's */
    g->qsa_layers = qs; g->qsa_prompt = qp; g->in_prompt = was;
    if (!ok) {   /* the head's rows are its KV rows only: the CPU takes this pass and the next ones */
        fprintf(stderr, "[qwen38-metal] the MTP head's pass of %d rows at %d failed on the GPU: its passes are the CPU's "
                        "from here on\n", S, pos_base);
        g->mtp_on = 0;
        if (g->kv_valid[L] > pos_base) g->kv_valid[L] = pos_base;
        if (g->pk_valid[L] > pos_base / R) g->pk_valid[L] = pos_base / R;
        return 0;
    }
    g->mtp_passes++;
    if (logit) g->mtp_drafts++;
    g->t_mtp += now_s() - t0; g->t_mtp_wait += tw; g->t_mtp_moe += tm;
    return 1;
}
#endif
