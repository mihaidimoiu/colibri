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

## Route A, phase 4 (2026-12-07): prompts and verifies on the GPU

Every q38 kernel takes `rows` rows now (consecutive positions from `pos`, the grid's y or a loop
over them; a row's bits do not depend on the others, so a decode step is the one-row case), and
`q38m_forward` runs any forward the engine asks for: a decode step, a verify (k + 1 <= 8 rows), a
prompt. A prompt is cut into segments of `Q38_METAL_PROMPT_ROWS` rows (1024); a segment's rows run
every layer together (`q38m_rows`): the matrices on all its rows (`q36_dot_gq`/`q36_dot_i8` with
rows, the matrix units in fast mode past 8), DeltaNet's convolution and recurrence over the rows in
order (one dispatch; in fast mode the recurrence keeps a head's state in registers,
`q38_dn_rec_tile`, 64 columns a threadgroup, then `q38_dn_gnorm`), the PLE gate per (row, stream)
and its convolution over the rows in order, the index keys and K/V rows of all rows written first,
the block keys the segment completes pooled once, then each row's scores, selection and attention
`Q38M_ATT_ROWS` (32) rows at a time (rows below the budget attend to rows 0 .. pos, those past it to
their own selection), the values summed in chunks of 64 rows (a verify's and a decode step's: 16).
At each layer the GPU stops after the router's logits; the CPU routes every row (`q38_route_row`,
`rt_route` per row), sorts the choices by expert (the cached ones first) and loads them: where the
layer's cache holds them all, one `q38_expert_get_batch`; else groups of half the cache, the GPU
through a group's products (a mark) before the group after the next is loaded, so the LRU never takes
a slot the GPU still reads. `q36_expert_*_gq` run eight slots a call on the segment's pairs; the next
layer's HC apply sums each row's eight outputs in rank order. The final read and the LM head run on
the rows the engine asks logits of (the last; a verify's all). The n-gram rows, the history and the
RoPE angles are the host's. Declined: the echo's read-out (every row's logits), pictures,
`KV_SLOTS>1`, `Q38_METAL_PROMPT=0` (prompts), `Q38_METAL_VERIFY=0` (verifies). A served prompt's STOP
is honoured between two segments.

A verify (prompt lookup's drafts, or the MTP head's) keeps a copy of the DeltaNet state and ring and
the PLE ring after each of its first k rows on the GPU, the copy written by the dispatch that computes
the row (those rows run a dispatch each, as the Vulkan chain's `q38c_deltanet` does), the n-gram
history on the host as `q38_ple` keeps it; a rejected draft swaps the copy in (`q38m_rollback`,
`snap_valid`), the host swapping its own pointers as before (its copies are not written: the GPU's
state is the truth until synced). A verify's rows get a decode step's bits: matrices of 8 rows or
fewer run the one-row kernels' arithmetic (as in the qwen36 graph), the attention sums its values
in 16-row chunks as a decode step does, DeltaNet keeps the one-row kernel. On the fixture, prompt
lookup's forced drafts (all right, every other first wrong, a moving wrong row, the third wrong)
give the tokens and the logits of plain decoding bit for bit, in exact and fast mode.

Measured on the UD-Q4_K_XL, cache 165 a layer, a 32 GB M1 Max (default settings unless said;
`docs/qwen38.md`'s first 12 KB and a request for a summary is the 3,852-token prompt):

| | |
|---|---|
| 3,852-token prompt, time to the first token | CPU 172 to 181 s; GPU 22.3 s at 1,024 rows a segment (of which 13.8 s waiting on the GPU, 8.2 s the CPU's routing and expert loads), 27.4 s at 512, 19.3 s at 2,048 (0.5 GB more held, swap grew 264 MB); 34.7 s at 512 before DeltaNet's prompt kernel kept the state in registers |
| decode after it, 128 tokens | 17.5 tok/s with prompt lookup on (18 verifies on the GPU, 15 of 32 drafts kept), 18.5 with it off; phase 3 7.0 and 12.1 (every verify then the CPU's) |
| the first decode step after the prompt | after the GPU's prompt 181 ms (512 rows a segment) and 562 ms (1,024); after a CPU prompt (`Q38_METAL_PROMPT=0`) 684 ms, of which 594 ms the kernel's scheduling of the step's 81 batches and 67 ms their GPU time (`QWEN36_WAIT_STATS=1`): the expert heaps the CPU's prompt grew (12.8 GiB) made resident at the first batch; phase 3 measured 4.7 to 5.2 s on a machine deeper in swap |
| exact (`QWEN36_METAL_EXACT=1`, the CPU's exact settings), the France question, 32 tokens | the same text; within 3.41e-6 of the largest logit, argmax equal on 32 of 32 (the prompt and a verify on the GPU) |
| exact, 287-token prompt, 4 tokens | within 3.45e-6, argmax equal |
| exact, 1,146-token prompt, 4 tokens | within 1.8e-2 of the largest logit on the first row (2.7e-2 the worst), argmax equal on 4 of 4 |
| two exact GPU runs of a 2,033-token prompt that differ only in the attention's chunks (64 rows and 32 rows at a time, against 16 and 8) | 1.1e-2 apart on the first row, argmax equal on 4 of 4; a run repeated: the same bits |
| `Q38_METAL_QSA_CHECK=1`, 2,274-token prompt, exact | 2,300 selections (2,230 of them the prompt's rows), none differing from the CPU's code; 1,244,880 block scores and keys, none differing in a bit |
| short prompt, 128 tokens, CPU / GPU alternated | CPU 8.38 and 8.30 tok/s; GPU 14.57 and 14.28 (phase 3: 13.3); the default text the CPU's for 229 bytes, then "renowned for its large collection" against "known for its extensive collection" |
| peak footprint, the long prompt | 20.9 GB (20.6 at 512 rows a segment) |

The exact gap past a few hundred rows: on the fixture the GPU's prompt is within 1e-6 of the CPU at
every length tested, and on the real model within 3.5e-6 at 287 rows, but at 1,146 rows 1.8e-2. Two
GPU runs whose arithmetic differs only in how the attention groups its sums of values (the CPU's
order is a third: its selection's) are as far apart as either is from the CPU, and a segment size of
512 or 2,048 gives the same bits: rounding differences in the sums' order, amplified over a long
prompt's rows and 40 layers, not a kernel that differs from the CPU's operations (each one's own
check holds: QSA's selections, the decode steps after a CPU prompt within 3.2e-5 in phase 3). Not
proven: a CPU run with its own sums reordered would settle it.

The kernels of a GPU prompt (`QWEN36_KERNEL_PROFILE=1`, a dispatch an encoder, 512 rows a segment):
the GGUF dense products 4.2 s, DeltaNet's recurrence 2.3 s (9.8 ms for 512 rows: 19 us a row, the
rows in order), the routed experts 4.1 s, the attention 2.0 s, the routers' float products 1.2 s,
the rest under 0.2 s each; the CPU's routing and loads (misses of a segment's experts, 165 of 256
cached a layer) 8 to 9 s.

What remains: the CPU's loads and the GPU's work one after the other at every layer (8.2 of the 22 s
prompt; 11 of a 55 ms decode step): a layer's loads beside the next segment's or step's GPU work
(the step ahead); fewer misses by running a layer over the whole prompt (the Vulkan chain's layer by
layer); DeltaNet's prompt rows in chunks (qwen36's `q36_dn_chunk_*`); the MTP head (its head on the
CPU, off by default).

### Phase 4's exact gap on long prompts, measured (2026-12-08)

The 1,146-token prompt in exact mode (`GQ_EXACT=1 Q38_KV=f32 Q38_NATIVE_BF16=0 Q38_TRUNK_CPU_INT8=0
Q38_MTP=0`, the GPU with `QWEN36_METAL_EXACT=1`), 4 new tokens, max |diff| / max |logit|:

| | against the CPU |
|---|---|
| the CPU reading the prompt a row at a time (`Q38_PREFILL_BATCH=0`) | 0 (bit for bit) |
| the GPU, segments of 8 rows (a decode step's arithmetic for every row) | 1.18e-3 |
| the GPU, segments of 1,024 rows (the default) | 1.82e-2 (2.71e-2 worst); against the 8-row run 1.79e-2 |

The same text and the same argmax in all four. The CPU's rows do not depend on how the prompt is cut;
the GPU's do, through attention: a prompt row's attention sums its positions in chunks, a decode
row's in one pass, and the CPU's in the order its selection ranks them. The difference starts in the
last bits and grows with the rows computed that way (3.2e-5 after 63 GPU rows, 1.2e-3 after 1,146).
Not a wrong result, but exact mode is not the CPU's arithmetic past a few hundred GPU rows; an
exact-mode attention summing in the CPU's order would close it (a follow-up, for the tests' sake).

## Route A, phase 5 (2026-12-08): decode steps ahead of their routers

`Q38_METAL_AHEAD`, `c/qwen38_metal.h` (`q38m_ahead_start`'s note), after the qwen36 graph's
`QWEN36_DECODE_AHEAD`. The GPU routes each layer itself (`q38_route`) and the experts' kernels find their
slots in a table of GPU addresses, every layer's experts by key layer E + expert (`q36_expert_*_gq_tab`,
the table brought up to the CPU's per-layer LRU caches before each window, `q38m_table_sync`), so the
layers of a window are encoded before any router has run. A choice whose expert the layer's cache lacks
sets the gate (buffer 30, `q36_gpu_gate`) with its layer: every q38 kernel (and the int8 trunk's small-batch
kernels a verify uses) checks it and does nothing, so the state is as that layer's trunk, router and shared
expert left it; the CPU then takes that layer as a step that waits does (`q38m_experts`: its routing of the
same logits, the misses read) and goes on from the next. The layers that ran go into the cache's books as a
waiting step would have put them (`q38m_ahead_books`: the same `q38_expert_get_batch` calls in the same
order, so the recency, the hits and misses, the route trace and the usage history are the waiting path's).
A gated scope (`q36_gpu_gate_scope`) names any kernel encoded ahead without the check.

`q38_route` is `q38_route_row` bit for bit. Its softmax's exponentials are Apple libm's `expf`, which is
not correctly rounded (1.19 million of the 1.12 billion floats in [-104, 0] differ from the double
`exp` rounded) and which Metal's `exp` misses on 21.9 million: it is, disassembled (`dyld_info
-disassemble` of `libsystem_m`), k = rint(x 128 / ln 2) by an fma against 1.5 2^52, r = x 128 / ln 2 - k
fused, 2^(k / 128) from a 128-entry table, and 1 + r (c1 + c0 r) in three more fmas, rounded to float. The
kernel runs those six double operations in integers (`q38_sd`: m 2^e, a 128-bit fma rounded once to
nearest even), and the CPU's double sums and divisions of the gates the same way. Checked: every negative
float (2,139,095,041) through the engine's `q38_expf` against the host's `expf`, none differs (the engine
also checks 65,536 of them at start and says so if another libm differs); the emulated sums and
divisions against the CPU's on 1.6e8 random cases and the fast division against the long one on 5e7; the
kernel's choices and gates against `q38_route_row` on 160,000 choices of random and tie-crafted logits,
none differs. The exponentials it computes exactly are the few that can rank (every x within 2^-16 of the
K-th largest: Apple's `expf` is non-decreasing, and from x >= -80 strictly smaller that far below, checked
on every float), one a lane of a SIMD group; the K gates' sum is exact in doubles when each is 2^-27 or
more (an integer sum). About 36 to 45 us a dispatch on the M1 Max.

Two ways with a cache that does not hold every expert, both measured, neither faster here:

- Windows (`Q38_METAL_AHEAD_WINDOW=N`): about a choice a layer misses (88% of the choices hits), so a window
  stops almost every layer, and the layers encoded behind a miss cost their dispatches.
- Layer by layer with the experts read ahead (`Q38_METAL_AHEAD=1`, `q38m_pipe`): at the start of layer i
  the GPU reads the streams as the MoE will and routes them by the layer's router (a guess); the CPU,
  woken by that batch's end, reads the guessed experts its cache lacks while the GPU runs the layer's
  trunk, and only then encodes the route and the experts. The guess's quality on the real model over
  128 tokens, of the choices and of the misses it names: the MoE's HC read before the attention 79% and
  67%; the previous layer's MoE input by this layer's router 59% and 40%. Of the experts read ahead, the
  share then chosen: that MoE read 75%, the attention's HC read 52%, the MoE read with the last step's
  mixing of the streams (no matrices) 66%. More names (`Q38_METAL_GUESS` 10, 12) read more and stop less,
  at the same speed.

Measured on the UD-Q4_K_XL, cache 165 a layer, a 32 GB M1 Max:

| | |
|---|---|
| exact (`QWEN36_METAL_EXACT=1`, the CPU's exact settings, `Q38_MTP=0`), the France question, 32 tokens | layer by layer, windows of 4 and the default: the waiting path's logits bit for bit (31 forwards, a verify among them); against the CPU 1.91e-6 of the largest logit, argmax 32 of 32, the same text |
| short prompt, 128 tokens, default settings, waiting and ahead (layer by layer) alternated after a warm-up | waiting 14.14 and 14.55 tok/s; ahead 13.71 and 13.92 |
| the same, prompt lookup off, the last 64 steps | waiting 54.4 ms a step (29.3 of it the GPU's own), layer by layer 52.4 (35.9: the guesses, the routes, the stopped layers again), windows of 4 53.6 (34.3) |
| 512 tokens | waiting 19.69 tok/s, layer by layer 19.83 |
| layer by layer, a step | 85% of the layers ahead, 5.8 stops (1.5 ms each), 19 experts read ahead (75% then chosen), 14 ms of reads beside the trunks |
| 3,852-token prompt, time to the first token | 21.4 s, its rows routed on the GPU (the CPU's routing 0.77 s to 0.03 s); 21.6 with the CPU routing them; phase 4 21.9 |
| decode after it, 128 tokens | 17.0 to 18.5 tok/s, waiting or ahead (the runs' spread) |
| peak footprint | the default as phase 4 (16.9 GB short, 20.9 GB the long prompt); layer by layer 17.7 GB short (the reads ahead not chosen fill the caches sooner); swap 3,059 MB at the start, 3,099 after the first long-prompt run, no growth in the others |

Why no gain: the misses' reads (0.7 to 0.8 ms a 1.8 MB expert from the SSD; reading each tensor in four
chunks at once was slower) take as long as the GPU's work (about 19 of a step's 55 ms against 29), and only a layer's
trunk (about 0.5 ms) is there to hide them behind, while going ahead costs the GPU 5 to 7 ms a step.
So the default runs ahead only when every layer's cache holds all of its experts, where nothing is read
and a step is one batch (the qwen36 graph measured +27% so, on Qwen3.6); that case is tested on the
fixture, not on this 32 GB machine (the slots would need 18.5 GB). With a shorter cache the steps wait,
as in phase 4, with two changes that keep the bits: a layer's cached experts' products run while its
misses are read (`q38m_experts` splits them), and a prompt's rows are routed on the GPU
(`Q38_METAL_ROUTE_ROWS`). Layer-major prompts (each layer's experts read once per prompt instead of once
per segment) would cut the prompt's reads but hold every row's eight expert outputs (252 MB at 3,852
rows), so they are not done (phase 6 did them).

## Route A, phase 6 (2026-12-08): prompts layer by layer

`Q38_METAL_LAYER_ROWS` (4096), `c/qwen38_metal.h` (`q38m_rows_lm`). A prompt of more than one segment
(`Q38_METAL_PROMPT_ROWS`, 1024) no longer runs every layer on a segment before the next segment: every
segment of a chunk of up to 4,096 rows goes through a layer, then the chunk's rows are routed at once (on
the GPU), one wait, and the CPU finds and loads the layer's experts once for the chunk (`q38m_experts` on
all its rows: groups of half the cache where the layer's cache holds fewer than the chunk chose), their
products run on all the chunk's rows, then the next layer. A segment's trunk is the same kernels on the
same rows as before (the DeltaNet, PLE and KV rows carried from segment to segment as between segments);
only the experts' products take more rows a call. What the segments of a layer share lives for the chunk
(`q38m_rows_reserve`'s `prows`): the MoE's input, its pending outputs (top-k rows of hidden a row) and
gates, the shared expert's output, the router's logits, the n-gram rows and the angles, about 108 KB a row
here (0.42 GB at 4,096 rows); a segment's kernels read views of them (`q38m_seg_bind`). The streams are the
host's own: `q38_forward` allocates a prompt's page aligned (`q38m_hyper_alloc`) and the GPU wraps them, so
the chunk's four streams (126 MB at 3,852 rows) are not copied. The CPU's routed sum (a layer left to the
CPU) now lives in the experts' output buffer, which the HC apply reads instead. A longer prompt runs in
chunks of whole segments; `0` keeps segment by segment. A served prompt's STOP is checked between layers.

Measured on the UD-Q4_K_XL, cache 165 a layer, the 3,852-token prompt, 8 new tokens, alternated after a
warm-up, nothing else running:

| | time to the first token | the prompt on the GPU: waiting / the CPU's choice and loads | misses | peak footprint |
|---|---|---|---|---|
| segment by segment (`Q38_METAL_LAYER_ROWS=0`) | 20.53, 20.62 s | 13.0 / 7.2 s | 14,481 | 20.85 GB |
| layer by layer, one chunk (default) | 15.78, 16.15, 16.04 s | 11.0 / 4.5 s | 9,650 | 21.15 GB |
| chunks of 2,048 rows | 18.01 s | 11.7 / 6.0 s | | 20.96 GB |

(The misses are the run's, its 7 decode steps included.) Swap: 2,915 MB before the first run, 3,213 after
it (the warm-up), 3,381 to 3,413 MB over the rest with no growth from a run. The GPU's part shrinks too
(13.0 to 11.0 s): fewer, larger expert batches and one wait a layer instead of four.

Exactness: in exact mode (`QWEN36_METAL_EXACT=1`, the CPU's exact settings) the 3,852-token prompt's
logits layer by layer are segment by segment's bit for bit (3 rows; 134.5 s each in exact mode); in the
default settings too (3 rows, `cmp` equal). On the fixture (`test_prompt_layer_by_layer`): LONG in segments
of 8 rows, one chunk of 64 or chunks of 24, the host's streams wrapped or copied, every expert cached or 10
a layer: the CPU's tokens and logits within 1e-6, every prompt row's QSA selection the CPU's, and the
logits' bits of the segment-by-segment run, with fewer misses (1,970 or 2,302 against 2,928 with 10 a
layer). In fast mode on the fixture's 8-row segments the experts' products move from the one-row kernels
to the matrix units' tiles (more than 8 rows a call), 3e-7 of the largest logit from segment by segment,
the same tokens; at the real prompt's 1,024-row segments both use the tiles, and the bits were equal.

### Phase 6, the MTP head on the GPU (2026-12-08)

Before: under Metal the head (one HC layer with QSA and the MoE, 38 MiB of dense weights here, its own
expert cache) ran on the CPU and was off unless `Q38_MTP=1`. Each draft was then a CPU pass of the layer
and of the whole vocabulary's lm_head (the GPU path keeps the lm_head as the file's Q6_K, so the CPU has
no int8 rows to score a draft list from). Measured, the France question, 128 tokens, default settings,
alternated after a warm-up: off 14.65 and 14.37 tok/s, `Q38_MTP=1` 13.86 and 13.94 (2.44 tokens a forward,
72.1% of the drafts accepted, peak footprint 17.66 GB against 16.86).

Now `q38m_mtp_rows` runs the head's passes on the GPU, as the Vulkan chain's `q38c_mtp_rows`: the token's
embedding (the host's row) normed and through fc_embedding, added to each stream normed and through
fc_hidden (`q38k_hc_apply` with inject weights of 1: the CPU's one addition), then `q38m_trunk` at index
`c.layers` (the head's KV and index-key rows are the host's, wrapped, and QSA's selection runs past the
budget), its shared expert, its routed experts through `q38m_experts` on its own cache's slots (cut from
the Metal heaps like the model's), their sum in the HC apply; with a draft, the last row's mixer and
lm_head over the whole vocabulary, the CPU taking the argmax; a deeper draft's pass reads and returns the
head's streams. Every pass makes the head's block keys from its first row on again, so a deeper draft's
tail row, overwritten later by the settled pair, leaves no stale key. The head's arrays are the model's
with a row more (`q38m_nl`). `Q38_METAL_MTP=0` keeps the head's passes on the CPU. With the head on the
GPU, `Q38_MTP` unset now drafts under Metal as on the CPU.

| | |
|---|---|
| exact (`QWEN36_METAL_EXACT=1` and the CPU's exact settings, `Q38_MTP=1`), the France question, 32 tokens | the head's 11 first-draft records (`Q38_MTP_DUMP`) within 2.21e-6 of the CPU head's largest logit, argmax 11 of 11; the model's logits within 3.41e-6, the same text, the same acceptance (19 of 22) |
| default, 128 tokens, off / on alternated after a warm-up | off 14.22 and 14.47 tok/s; the head's drafts on the GPU 15.47 and 15.66 (+8%; 2.44 tokens a forward, 52 verifies of three rows); again with the final build, the head on by default: 15.57 and 15.61 against `Q38_MTP=0` 14.47 and 14.44 |
| one draft a verify (`Q38_MTP_DRAFTS=1`), one run | 15.44 tok/s (1.79 tokens a forward) |
| the gate picking the depth (`Q38_MTP_DRAFTS=0`), one run | 14.99 tok/s (1.76 tokens a forward) |
| the head's passes | 105 a run (195 rows, 104 drafts) in 0.50 to 0.52 s: about 5 ms a pass, 3.5 of them waiting on the GPU, 1.2 the CPU's loads of its experts |
| default text | the same with the head on the GPU, on the CPU and off (128 tokens) |
| the 3,852-token prompt, 128 tokens | first token 17.34 s against 16.36 s off (the head reads the prompt's 3,851 rows, about 1 s); the decoding after it 20.0 tok/s against 17.3 (prompt lookup, 1.15 tokens a forward); the 128 tokens' total the same, 23.7 s |
| peak footprint | 17.69 GB against 16.81 (short), 21.52 against 21.10 (the long prompt; the prompt had filled the caches); swap 3,325 MB before and after |

Why the gain is small: a verify of three rows took about 115 ms against a decode step's 57. Its rows
choose about 20 experts a layer, so it reads about 105 misses from the SSD where a step reads 40, and the
run's misses barely change (5,474 with the head, 5,038 without): the SSD's reads, not the GPU's work, are
most of a token's time with 165 of 256 experts cached, and drafts only save the GPU's per-forward part.
So the default changed for a measured 8% on short prompts and the same total on the long one; the
footprint grows by the head's cache (up to 0.33 GiB) and the verifies' copies.

On the fixture with a head (`write_fixture(mtp=True)`, its matrices Q5_K): exact, the head's draft
records within 1e-5 of the CPU head's (measured 9.7e-7), with mirrored KV rows and a cache of 10 a layer
too; the forced drafts (all right, every other wrong, all rejected, a moving wrong row) give plain
decoding's tokens and logits' bits on the GPU in exact and fast mode, and under the forcing the head's
records are the CPU head's. Not done: the head's prompt rows layer by layer with the model's (they are a
second pass over the prompt, in segments); a draft list scored on the GPU (it scores the whole
vocabulary); deeper drafts' logits are not dumped (`Q38_MTP_DUMP` records first drafts, as on the CPU).

## Recommendation as first written


1. Route 0: install MoltenVK and shaderc, build `qwen38` with `VK=1`, download the UD-Q4_K_XL
   GGUF, measure tok/s against the CPU. This needs your go-ahead for the installs and the 35 GB.
2. If it is far below Qwen3.6's 30 tok/s, route A in its phases, each landing with a test against
   the CPU oracle and a record, as the qwen36 work did.
