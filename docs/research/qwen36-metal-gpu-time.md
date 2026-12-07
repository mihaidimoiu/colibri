# Where the Metal graph's GPU time goes in a decode step, and what could take it down

Research of 2026-12-07 on a MacBook Pro M1 Max, 32 GB, macOS 27.2.1, with other programs open and
about 11 GB of swap in use. Qwen3.6-35B-A3B, the container `coli setup` downloads, the default
12 GiB expert cache, decode ahead on (the default), fast mode, `QWEN36_MTP=0`. Measured, not tuned:
single runs and microbenchmarks, enough to rank the levers, not to claim a speed-up. Each lever
named below needs its own experiment record before it lands.

## The step

`QWEN36_WAIT_STATS=1`, 320 tokens ([plain-320.txt](qwen36-metal-gpu-time/plain-320.txt)): 28.9 tok/s
over the run, **26.8 ms a decode step, of which the GPU is busy 20.7 ms** and idle 6.1 (the CPU
loading experts the cache missed, 92.6% hit rate, 3.5 windows stopped a step). The idle part is
the cache's size on 32 GB and was analysed in the plan (parked: a ceiling of about 5%). This
document is about the 20.7 ms.

## What a step moves

From the model's shapes (hidden 2048, 30 DeltaNet and 10 attention layers, 248,320-word vocabulary,
8 experts of 2048×512 a layer and a shared one):

| | bytes a token |
|---|---|
| dense matrices in int8 (DeltaNet and attention projections, shared expert, LM head) | about 1.92 GB, of which the LM head 0.51 GB |
| the 8 routed experts a layer, int4 with group scales | about 0.57 GB |
| **total** | **about 2.5 GB** |

At the 352 to 358 GB/s this GPU reads in practice (the microbenchmark's pure read), 2.5 GB is
**about 7 ms**. The GPU's 20.7 ms is three times that: the step is not limited by memory bandwidth.

## Kernel by kernel

`QWEN36_KERNEL_PROFILE=1` (new, a measurement switch) gives every dispatch an encoder of its own and
has the GPU timestamp its start and end. Two runs of 64 and 320 tokens; their difference is 256
decode steps. In this mode the dispatches run strictly one after the other, so the sum (23.4 ms
waiting at every layer, 24.7 ms ahead) is above the normal run's 20.7 ms busy; the ranking is what
it is for. The profiled runs give the same text as the plain ones.

Waiting at every layer (`QWEN36_DECODE_AHEAD=0`, [wait-*.txt](qwen36-metal-gpu-time/)), per step:

| kernel | dispatches | ms | µs each |
|---|---|---|---|
| `q36_dot_i8_vec4` (dense int8 GEMV) | 330 | 10.04 | 30.4 |
| `q36_expert_gate_up` + `_down` (routed experts) | 88 | 4.72 | 54 |
| `q36_dn_aux` (DeltaNet's a and b, f32) | 30 | 1.05 | 34.9 |
| `q36_shared_gate_row` | 40 | 1.01 | 25.2 |
| `q36_dn_scan` | 30 | 0.98 | 32.8 |
| `q36_rmsnorm_wide` / `_fast` | 169 | 1.48 | 8 to 10 |
| `q36_router_select_row` / `softmax_fast` | 80 | 1.17 | 20.1 / 8.9 |
| 14 other small kernels (sums, gates, adds, conv, L2, rope, attention) | 340 | 2.97 | 6 to 25 |
| **total** | **1,107** | **23.4** | |

With decode ahead ([prof-*.txt](qwen36-metal-gpu-time/)) the step has **1,536** dispatches: about
430 are the rest of a window encoded after an expert that was not cached, which the gate makes
return at once.

## Microbenchmarks

[dotbench.m](qwen36-metal-gpu-time/dotbench.m): the GEMV kernel copied, a variant reading 16 bytes
a lane with 2 or 4 rows a SIMD group, and a plain read of the same bytes, on the step's shapes,
rotating over 640 MB so the reads come from DRAM ([microbench.txt](qwen36-metal-gpu-time/microbench.txt)):

| shape | today's kernel | wider variant | read alone |
|---|---|---|---|
| DeltaNet qkv 2048×8192 (16 MB) | 304 GB/s, 55 µs | 337 | 352 |
| DeltaNet z 2048×4096 (8 MB) | 257, 33 µs | 306 | 327 |
| out proj 4096×2048 (8 MB) | 227, 37 µs | 310 | 331 |
| shared expert 2048×512 (1 MB) | 122, 8.6 µs | 161 | 178 |
| LM head 2048×248320 (485 MB) | 377, 1.35 ms | 362 | 358 |

[tinybench.m](qwen36-metal-gpu-time/tinybench.m): a dispatch that touches one 2048-float row costs
the GPU **2.3 µs when it must follow the previous one** (a serial encoder, or a barrier after each)
and **0.07 µs when it need not** (a concurrent encoder, independent buffers).

## What this says

1. **The big matrices are already near the memory's speed.** The LM head reads at the ceiling; the
   DeltaNet and attention projections at 70 to 95% of it. A wider GEMV gains 8 to 35% on the
   medium shapes: about 0.5 to 1 ms a step. Worth doing, not the main lever.
2. **The step is a chain of 1,107 dependent dispatches.** Decode encodes into a serial encoder
   (`q36_encoder`; the concurrent mode with barriers exists, `q36_gpu_concurrent`, and only
   `qwen36_prefill_stream.h` uses it). So the DeltaNet's qkv, z and a/b projections, attention's q,
   k and v, the shared expert's gate and up and the router each wait for the one before, though
   none reads another's output. Every link costs at least 2.3 µs, and a small kernel cannot fill
   the GPU while it runs alone.
3. **A few small kernels are slow for their work**: `q36_shared_gate_row` sums 2,048 products on one
   thread (to keep the CPU's order), `q36_router_select_row` ranks 256 experts in one threadgroup,
   `q36_dn_aux` runs 32 SIMD groups over f32 rows. About 3 ms a step together in the profile.
4. **The skipped rest of a stopped window** costs its dispatches' links: about 430 × 2.3 µs ≈ 1 ms a
   step (the plan's earlier estimate, "well under 1 ms", was low).

## Levers, ranked

Estimates from the figures above; none is measured as a change yet.

| # | lever | the same logits? | estimate | size |
|---|---|---|---|---|
| 1 | **Concurrent decode**: encode a layer in the concurrent mode with a barrier only where a kernel reads what an earlier one wrote, so independent projections overlap | yes, bit for bit (the same kernels, only their overlap changes) | 2 to 4 ms of 20.7 | moderate: the graph's decode encoding gets explicit dependencies; the kernel library has the mode already |
| 2 | **Fuse the small kernels**: the RMSNorm into the GEMV that follows it (169 dispatches), router softmax and select into one, the MoE tail (`silu_mul`, `scale_rows`, `expert_sum`, `add`) into fewer, DeltaNet's `l2` and `conv` into one | exact mode: yes if each fused kernel keeps the CPU's order; fast mode: within its tolerance | 2 to 4 ms, overlapping with lever 1 | moderate to large, one fusion at a time |
| 3 | **Faster slow kernels**: a parallel top-8 for the router (the choices are comparisons: the same experts), a parallel sum for the shared gate in fast mode, more SIMD groups for `dn_aux` | router: yes; the others: fast mode's tolerance | about 1.5 ms | small, each on its own |
| 4 | **Skip the stopped window's rest** without its dispatches (indirect command buffers, or encoding the rest only on a hit) | yes | about 1 ms | large (the plan parked it at "under 1 ms"; now measured at about 1) |
| 5 | **Wider GEMV loads** (16 bytes a lane, rows sharing the input) | fast mode's tolerance (another summation order) | 0.5 to 1 ms | small |
| 6 | Fewer dense bytes: the dense matrices or the LM head in fewer bits | no: a quality trade, needs a quality measure | up to about 2.5 ms | moderate |

Levers 1 to 3 overlap: they all shorten the same chain. Together a plausible outcome is the GPU's
20.7 ms down to 13 to 16 ms, a step at 12 GiB from 26.8 to about 20 to 23 ms: **roughly 43 to 50
tok/s against 36.6 today**, with the cache misses' 6 ms then the larger part. With every expert in
memory (a Mac with 48 GB or more) the step would be the GPU's alone.

## Suggested order

1. Lever 3's router select (small, bit for bit) and lever 1 on one layer type, each as an
   experiment with a record: baseline and trial alternated, the same logits checked with `DUMP`.
2. Lever 1 for every layer; then lever 2's RMSNorm fusion (the most dispatches).
3. Lever 5 and the rest of lever 3 in fast mode with the graph's tolerance tests.
4. Lever 4 only if 1 to 3 leave the skipped dispatches a large share.

## Reproducing

- `make -C c qwen36 METAL=1`, then `OUT=<folder> docs/research/qwen36-metal-gpu-time/run.sh
  c/qwen36 <model folder> <label> QWEN36_KERNEL_PROFILE=1` (add `QWEN36_DECODE_AHEAD=0` for the
  waiting step); the per-step table is the 320-token run's lines minus the 64-token run's,
  divided by 256.
- `clang -O2 -fobjc-arc -framework Metal -framework Foundation dotbench.m -o dotbench` (and the
  same for `tinybench.m`).

## A fix found on the way

The prompt's expert matrices (`q36_expert_*_mm` after `q36_expert_*_mm4`) set no buffers of their
own and used those the kernel before left in the encoder. That is correct in one encoder, and the
profile's encoder per dispatch made them read nothing bound (the text changed at the first token).
They bind their buffers now; normal runs give the same text as before.
