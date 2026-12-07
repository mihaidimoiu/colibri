# Qwen4-35B-A3B on a Mac's GPU: what it would take

Research of 2026-12-07, from reading the code; nothing here is built or measured yet. "Checked"
means read in the code at the cited place; "estimate" means inferred.

## Where it stands

Qwen4-35B-A3B (upstream 2.4.0, catalog id `qwen4-35b`, unsloth's UD-Q4_K_XL GGUF) runs on the
`qwen38` engine. That engine has a CPU path, a CUDA chain and tier, and a Vulkan chain and tier
(`c/qwen38_chain.h`); it has no Metal path. On a Mac it therefore decodes on the CPU. A model of this kind on this Mac's CPU engine ran at 5.1
tok/s (Qwen3-Coder-30B, [its record](../experiments/qwen36-coder-graph-2026-12-02/README.md)),
against 30 to 37 for Qwen3.6 on the Metal graph. Qwen4 on the CPU here is not measured.

## What Qwen4 is, as `qwen38` runs it

Checked in `c/qwen38_core.h` unless marked.

- **40 layers**: three Gated DeltaNet layers, then one Qwen Sparse Attention (QSA) layer, ten times
  (`docs/qwen38.md`, the importer's `(i+1) % interval` rule). `model_type` `qwen4_moe_text`; outside
  the DFlash drafter the forward is Qwen3.8-Flash-Next's (`:1067`).
- **Hyper-connections (HC) instead of a residual**: every row carries four streams of the hidden
  size (`hc_count` 4, low rank `hc_lowrank` 320, `:1113`). Each layer reads the streams twice (before
  the mixer, before the MoE): a norm of each stream, a low-rank SiLU projection, a sigmoid mix of
  the four into one input, and an "inject" weight per stream (`q38_gr_read`, `:2186-2210`); the
  block's output is added back to each stream by its weight (`:2212-2218`). A final read feeds the
  LM head. There are no separate input and post-attention norms.
- **DeltaNet**: Qwen3.6's math, except that the gated norm's gate is a sigmoid, not SiLU (`:3951`).
- **QSA**: gated attention (as Qwen3.6's) plus an indexer. Keys are pooled into blocks of R tokens,
  scored against index queries with ReLU, the best `budget/R` blocks kept, and attention runs over
  the kept positions plus the incomplete last block (`:4028-4183`). The selection takes
  `min(blocks, budget/R)` blocks (`:4100`): **until the context passes the budget every block is
  kept, and QSA is plain causal attention.**
- **MoE**: 256 experts, top 8, softmax renormalised, a shared expert with a sigmoid gate: the same
  as Qwen3.6 (`:5637-5718`).
- **The n-gram embedding (PLE)** at one layer: bigram and trigram hashes pick 16 rows of an 11.5 GB
  table read from disk each token, then gated and passed through a small causal convolution
  (`q38_ple`, `:3670-3729`).
- **MTP head**: one HC layer with QSA and MoE (`:6463-6483`).
- Sizes (`c/setup_catalog.py`): experts 21.4 GB, dense 2.44 GB, MTP 0.6 GB, n-gram table 11.5 GB.

## Against the qwen36 Metal graph

| Part | The graph has it? | Work |
|---|---|---|
| GGUF matrices (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS) | yes, `q36_dot_gq` | reuse; slice Qwen4's fused tensors |
| DeltaNet | yes | reuse, sigmoid gate (the `q36_gate` kernel already has the mode) |
| Gated attention, KV, rotary | yes | reuse |
| Router, experts, expert cache, decode ahead | yes; 256 experts and top 8 are within the graph's limits | reuse; decode ahead's router guess needs the next HC read |
| HC read / apply | no | 4 new small kernels; the Vulkan chain has them (`c/shaders/chain_ew.comp`) |
| Residual data flow | `x` plus norms | rewritten around the four streams |
| QSA indexer and selection | no | new: port `c/shaders/chain_qsa.comp` (pooling, scores, a radix select); not needed while the context is within the budget |
| Attention over selected rows | no | new gather variant |
| PLE | no | host-side hashing and reads (reuse qwen38's), 2 matrices and a gate-and-conv kernel (`c/shaders/chain_ple.comp`) |
| MTP head | the graph's is Qwen3.6's, and not on GGUFs | leave off at first |
| Pictures | the graph takes none | stay on the CPU |

Nothing in it is impossible: every operation has a reference in qwen38's CPU code and in its Vulkan
shaders.

## Three routes

**0. Try the Vulkan chain on MoltenVK first (cheapest, unknown speed).** `qwen38` already runs its
trunk and an expert tier on Vulkan, and the Vulkan backend loads `libMoltenVK.dylib` on macOS
(`c/backend_vulkan.c:78`); `docs/vulkan.md` records validation runs on MoltenVK. Needs Homebrew's
`molten-vk` and `shaderc` (for `glslc`), `make -C c qwen38 VK=1`, the Qwen4 GGUF (about 35 GB with
the n-gram table) and `COLI_VULKAN=1`. Whether it is fast on an M1 Max is unknown: MoltenVK
translates the shaders to Metal and nothing here has measured qwen38 that way. A day's work to know.

**A. A Metal path inside `qwen38`** (recommended if route 0 is slow). A new `qwen38_metal_graph.h`
on qwen38's own model, built like the Vulkan chain and reusing the qwen36 Metal library as it is
(`qwen36_metal.m`, the kernels, the expert cache, its slot table and residency). Estimate: 400 to
600 lines of new Metal kernels (HC, QSA, PLE, gather attention, ported from the Vulkan shaders),
about 300 of wrappers, 1,200 to 2,000 of graph code. In phases: the trunk, HC and experts with
full attention (correct up to the budget); then QSA's selection; then the MTP head.

**B. Extend the qwen36 graph** (not recommended). The graph is tested against qwen36's CPU engine,
which has no HC, QSA or PLE, so this first means porting several thousand lines of qwen38 into
qwen36.c and moving Qwen4 between families: two CPU implementations of one model that can drift.
Qwen3-Coder was small only because qwen36.c already ran its shape.

## Testing

The oracle is qwen38's CPU engine in its exact settings (`GQ_EXACT=1 Q38_KV=f32
Q38_NATIVE_BF16=0 Q38_TRUNK_CPU_INT8=0`, as `c/tests/qwen4_moe_oracle.py` runs it), itself held to
transformers within 5e-7 a layer. The fixture writers (`c/tools/make_qwen4_moe_tiny.py`) need torch,
transformers and llama.cpp; a Metal test in the style of `c/tests/test_qwen36_graph.py` would want a
small standard-library writer of the qwen4moe GGUF shape, or a fixture generated once and kept. The
hard case is QSA's selection: a score that differs in its last bit can swap a block, so exact mode
must score in the CPU's order (the Vulkan shader does, `chain_qsa.comp:22`), and the test's budget
must be small enough for prompts to pass it.

## Memory on 32 GB

Experts 21.4 GB do not fit with everything else; a 12 GiB expert cache holds about 60% of them.
Dense 2.44 GB, MTP 0.6 GB and the cache come to about 17.5 to 18.5 GB (estimate; Qwen3.6 measured
16.9 GB at 12 GiB). The n-gram table is read 16 rows a token through the file cache and is not held.
It fits. Expected speed (estimate): below Qwen3.6's 30 tok/s on its GGUF, for the HC matrices and a
lower hit rate.

## Route 0 measured (2026-12-07): it does not work

Homebrew's `molten-vk` 1.4.2, `shaderc` and `vulkan-headers`; `qwen38` built with `VK=1`
(`CPATH=/opt/homebrew/include`: the Makefile does not look there) and run with
`COLI_VULKAN=1 COLI_VK_LOADER=/opt/homebrew/lib/libMoltenVK.dylib` (the loader is not on the
system's search path). unsloth's UD-Q4_K_XL, a 20-word question, 128 greedy tokens, one run each
after a warm-up, nothing else running:

| setting | tok/s | text against the CPU's |
|---|---|---|
| CPU (`COLI_VULKAN` unset), twice | 8.24, 8.34 | the reference; the two runs the same |
| the dense chain on the GPU (`COLI_VK_DENSE=1 COLI_VK_CHAIN=1`), experts on the CPU | 3.65 | the same for two lines, then another wording |
| the expert tier on the GPU, GGUF blocks as they are (`COLI_VK_TIER_GB=10`) | 5.91 | wrong from the first words |
| the expert tier on the GPU, int8 per 32 (`COLI_VK_GGUF_RAW=0`) | 6.49 | wrong: a repeated character |

- Vulkan finds the M1 Max through MoltenVK, and `tests/test_vk_chain` passes for the parts Qwen4
  reads (matrices, norms, DeltaNet, attention, MoE). It fails 90 checks elsewhere: full attention
  (`vkc_attn_full`, Qwen-Image's only), relative attention's bits, and one routing bias case.
- Unset, the expert tier's budget on a GPU sharing the CPU's RAM is a quarter of the free RAM,
  which came out as 0 KiB on this Mac with its swap in use: the tier then holds 2 experts.
- Every GPU setting is slower than the CPU, and the expert tier gives wrong text in both forms.
  Finding why (a shader feature MoltenVK translates wrongly) would not make the chain faster than
  the CPU.

## Recommendation

Route 0 is closed. A Mac's GPU for Qwen4 means route A: a Metal path inside `qwen38` on the qwen36
Metal library, in phases, each against the CPU oracle.

## Route A, phase 1 (2026-12-07): decode steps on the GPU, routed experts on the CPU

`make -C c qwen38 METAL=1` builds `c/qwen38_metal.h` (prefix `q38m_`) into `qwen38` on the qwen36
Metal library. A decode step (one row, within the indexer's budget of 2,048 positions, where QSA is
plain causal attention) runs every layer's hyper-connection reads and applies, DeltaNet with its
state, attention with its KV rows, the shared expert, the router, the PLE projections, gate and
convolution, the final read and the LM head on the GPU. Once a layer the CPU computes the routed
experts with the engine's own `q38_moe_ex` (`routed_only`), as the Vulkan chain's host step does,
and the GPU combines them. The n-gram rows are looked up on the CPU. Everything else declines to the
CPU after the GPU's state is copied back: prompts and verifies (more than one row), past the budget,
`KV_SLOTS>1`, pictures. The CPU and the GPU hand the state over both ways (the Vulkan chain's hooks:
sync, host wrote, rollback). On by default in a Metal build; `COLI_METAL=0` runs the CPU. MTP is
turned off with it (its verifies are prompts), unless `Q38_MTP=1`.

Measured on the real UD-Q4_K_XL, the 20-word question:

| | |
|---|---|
| exact (`QWEN36_METAL_EXACT=1`, the CPU's `GQ_EXACT=1 Q38_KV=f32 Q38_NATIVE_BF16=0 Q38_TRUNK_CPU_INT8=0 Q38_MTP=0`), 32 tokens | the same text; logits within 3.82e-6 of the largest on every row; the same argmax on 32 of 32 |
| default, 128 tokens, CPU / GPU alternated | CPU 8.27 and 8.04 tok/s (MTP on); GPU 9.85 and 9.75 (+20%) |
| default text | the same for 42 tokens, then "a historic monument in central Paris" against "in Paris" (fast arithmetic and the CPU's int8 activations) |
| a CPU step every third (`Q38_METAL_DECLINE_EVERY=3`, exact) | the same text, within 3.82e-6 |
| peak footprint | 15.6 GB against 15.5 |

A step is 85 ms: 36 waiting for the GPU (24 its own time, the rest 40 round trips) and 47 of routed
experts on the CPU, about 22 of them reading experts from the SSD. `c/tests/test_qwen38_metal.py`
(`make -C c test-qwen38-metal METAL=1`) writes a tiny Qwen4 GGUF with the real file's tensor types
and holds the GPU to the CPU: exact within 1e-4 (measured 6 to 9e-7), past the budget the CPU's
text.

Phase 2, in order: the routed experts on the GPU (an expert cache in GPU memory and the GGUF expert
kernels, `q36_expert_*_gq(_tab)`: the 47 ms), QSA's selection past 2,048 positions, prompts on the
GPU, then the step ahead and the MTP head.

## Route A, phase 2 (2026-12-07): the routed experts on the GPU

The CPU engine's expert cache stays the cache (a cache per layer, its LRU, its parallel loader); its
slots are cut from the Metal heaps the qwen36 graph's cache uses (`q36_tensor_new_pooled`, kept
resident with `q36_slot_residency`), each slot gate | up | down as the file's blocks
(`q38m_slot_storage`, the loader's hook), so the CPU's code and the GPU's kernels read the same
bytes, read once. Reusing qwen36's global cache instead (`qwen36_global_cache.h`) would have meant a
second cache beside the CPU's, or the CPU paths (prompts, declined steps) moved onto it. Per layer the
GPU stops after the router's logits as before; the CPU routes them with the CPU's own function
(`q38_route_row`, now shared by the CPU's decode paths: softmax, the first largest of a tie, the
`norm_topk` gates), gets the chosen experts (`q38_expert_get_batch`, a miss read from the GGUF), and
encodes `q36_expert_gate_up_gq` and `q36_expert_down_gq` on their slots ahead of the next layer; the
next HC apply sums the eight outputs in rank order, contracted as the CPU's loop is, then adds the
gated shared expert (`q38k_hc_apply_moe`). The per-layer types (Q4_K or Q5_K gate and up, Q6_K or
Q5_K down) are the kernels' arguments. Measured on the UD-Q4_K_XL, the same question, the cache of
the setup's plan (165 a layer):

| | |
|---|---|
| exact (as phase 1), 32 tokens | the same text; within 3.87e-6 of the largest logit on every row; argmax equal on 32 of 32; the same hits and misses (8,947 / 3,516) |
| default, 128 tokens, CPU / GPU alternated after a warm-up | CPU 8.22 and 8.32 tok/s (MTP on); GPU 13.36 and 13.12 (+60%; phase 1: 9.8) |
| cache 128 a layer | CPU 8.31, GPU 12.82 |
| a step | 57 ms: 38 waiting for the GPU (its own time 28.8 ms), 19 the CPU's routing and loads (the misses' reads, about 41 a step at an 88% hit rate) |
| peak footprint (`/usr/bin/time -l`) | GPU 17.2 GB, CPU 16.7; resident 16.1 to 16.7 GB against 12.1 (the heaps are resident whole); swap unchanged (2.31 GB before and after every run) |
| default text | the CPU's but one place: "museums located there" against "located in Paris"; the rest word for word (fast kernels, the CPU's int8 activations) |

`Q38_METAL_EXPERTS=0` keeps phase 1's split. The fixture's tests add a cache of 10 slots a layer
(misses and evictions during the GPU's steps, exact against the CPU with the same cache), a CPU step
every third with that cache, and phase 1's split. Tried and dropped: the independent projections of a
layer in concurrent encoders (`q36_gpu_concurrent`): the GPU's own time went from 29.2 to 30.8 ms
(the encoder changes cost more than the overlap saves). Not done: folding the inject rows into the HC
down product and the shared gate into the router (about 120 dependent dispatches a step, at 2.3 µs
each well under a millisecond).

What remains: the GPU idles while the CPU reads a layer's misses (19 ms a step): the step ahead
(the qwen36 graph's decode ahead: slot tables and `_tab` kernels, the gate at buffer 30) is the
lever; then QSA past 2,048 positions, prompts on the GPU, the MTP head.

## Route A, phase 3 (2026-12-07): QSA's selection on the GPU, decode steps at any position

Past the indexer's budget a decode step no longer declines. `q38_attention`'s phases A and B, one
row, are kernels of the qwen36 library: `q38_idx_prep` (the index queries normed and turned at the
row's position, the raw index key into the index-key cache), `q38_qsa_pool` (a block's key: the mean
of its R index keys, normed, turned at its first position; made once, when a step completes the
block, and kept, `pk_valid` blocks a layer), `q38_qsa_score` (sum of ReLU(q_h . key) over the index
heads, over sqrtf(ID): the CPU's `q38_dot8` lanes and tree, its additions in its order, so its
bits) and `q38_qsa_select` (the budget / R best blocks by `q38_block_desc`'s rule, equal scores the
lower block: a radix select a byte at a time and prefix sums, `chain_qsa.comp`'s mode 2), whose
positions, then the tail's, the attention reads. While a row sees every block (pos + 1 < budget +
R) the attention reads rows 0 .. pos as before. The attention is four dispatches now (scores a
thread per row and head; softmax a group per head; the values a group per KV head and 16 rows, the
heads of a group sharing the V reads; their sum per head, times the gate): the single kernel had 16
threadgroups and summed the softmax's denominator on one thread. The order of the CPU's sums is its
selection's (blocks by score), which no GPU list keeps; the GPU's is the positions', in both modes.

The KV rows: `ensure_kv` allocates the host's K, V and index-key rows page aligned in a METAL=1
build (`q38_kv_falloc`) and the GPU wraps them (`q36_tensor_wrap`, `newBufferWithBytesNoCopy`):
one copy as long as the context the engine was started with (10 layers x 2 KV heads x 256 x 2 +
128 floats: 45 KiB a position; 172 MiB at 3,916), written by whichever side runs the step. Rows the
host allocated otherwise are mirrored (`Q38_METAL_KV_WRAP=0` forces it), as phase 1's were.
`Q38_METAL_QSA_CHECK=1` recomputes every selection on the host with the CPU's code from the GPU's
indexer rows and counts what differs.

Measured on the UD-Q4_K_XL, cache 165 a layer, a prompt of the first 12 KB of `docs/qwen38.md`
and a request for a summary (3,852 tokens; the prompt is the CPU's in every run, 172 to 176 s):

| | |
|---|---|
| exact (as phase 1; GPU with `COLI_LOOKUP=0`), 64 tokens | the same text; within 3.2e-5 of the largest logit (worst row); argmax equal on 64 of 64; 63 of 63 decode steps on the GPU |
| `Q38_METAL_QSA_CHECK=1` on that run | 630 selections, none differing from the CPU's code; 611,490 block scores and keys, none differing in a bit; no index query differs |
| default, 128 tokens, `COLI_LOOKUP=0` | CPU 6.3 tok/s of decoding (127 tokens in 20.3 s); GPU 12.1 (10.5 s), of which the first step 4.7 s, the last 64 steps 44.3 ms each (22.6 tok/s) |
| default, 64 tokens, lookup on (the default) | CPU 5.6 tok/s of decoding (2.10 tokens a forward: the text copies the document); GPU 7.0, 44 steps on the GPU and 16 declined (the prompt and 15 verifies) |
| default text | the CPU's for 18 tokens, then another continuation of the document (fast kernels, the CPU's int8 activations; the exact run is the CPU's) |
| GPU's own time a step at 3.9k | 30.2 ms (short prompt 30.1): the attention and QSA are not what the long context costs |
| the France question, 128 tokens, default | 14.4 tok/s (phase 2: 12.8); a step 52.9 ms |

The first GPU step after the 3,852-token prompt waits 4.7 s (after a 21-token prompt: 168 ms) while
the GPU's own time stays 30 ms a step: the prompt filled the expert cache (12.84 GiB of slots in
the heaps against 9.1 GiB after the short prompt) on a machine already in swap, and the heaps are
taken up again for the GPU. With the KV rows mirrored instead of wrapped it is the same, so it is
not the wrap.

The attention kernel, on its own (a microbenchmark of 16 heads over 2 KV heads of 256, 10 calls a
batch): 490 and 997 µs a layer at 1,000 and 2,048 rows before (the kernel stopped at 2,048); 145
µs at 2,048, 148 at 2,051 (the most QSA keeps), 269 at 4,096 after. At position 4,098 the indexer
adds 6 µs (`q38_idx_prep`), 8 (a block's key), 26 (1,024 scores) and 19 (the selection) a layer.

The fixture's tests: every decode step on the GPU under, across and past the budget; QSA past it
with `Q38_METAL_QSA_CHECK` (no selection, score, key or query differing); the KV rows mirrored; CPU
steps between (the block keys of the rows the CPU wrote made again); the fast kernels past the
budget; and `write_fixture(ties=True)` (the index queries the negated index key: most blocks score
0, 44 of 78 selections cut through equal scores), which fails when the GPU keeps the higher of
equal blocks.

What remains: prompts and verifies on the GPU (the 172 s prompt and lookup's verifies are the
CPU's), the residency wait of the first step after a long prompt, and a context past the
attention's 4,096 rows needs a budget above 4,093 (Qwen4's is 2,048: never).

## Recommendation as first written


1. Route 0: install MoltenVK and shaderc, build `qwen38` with `VK=1`, download the UD-Q4_K_XL
   GGUF, measure tok/s against the CPU. This needs your go-ahead for the installs and the 35 GB.
2. If it is far below Qwen3.6's 30 tok/s, route A in its phases, each landing with a test against
   the CPU oracle and a record, as the qwen36 work did.
