# qwen36's Metal graph against llama.cpp on a 32 GB M1 Max, and reads past the file cache

Three questions from the audit of 2026-11-29, on one machine (MacBook Pro M1 Max, 8
performance and 2 efficiency cores, 32 GB, macOS 27.2.1), with other programs open and
9 to 11 GB of swap already in use throughout:

1. Is another engine really about twice as fast on this model here? **Yes: llama.cpp
   decodes at 52.4 tok/s, the Metal graph at 20.9 on the same file.**
2. Is the difference the experts read from disk? **No.** With 96% of the experts found
   in the cache, reading the rest is 4 of a token's 33 ms.
3. Does reading experts past the file cache (`F_NOCACHE`) help a cache that holds every
   expert? **No change**: 24.79 against 24.90 tok/s, and no swap either way.

Every run is in [progress.txt](progress.txt). These are single runs or three a side on
a machine in use, enough to answer the three questions and not a tuned comparison.

## 1. The same file in both engines

unsloth's `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (20.6 GiB), the first 2,048 bytes of
[chat.txt](../qwen36-prefetch-2026-10-18/chat.txt) as the prompt (476 tokens), 256
generated tokens.

| | llama.cpp 1.1.0, Metal, all layers on the GPU | colibri qwen36, Metal graph, default cache (8 GiB) |
|---|---|---|
| decode | 52.41 ± 1.84 tok/s (3 repeats) | 20.91 tok/s (1 run) |
| prompt | 770 ± 79 tok/s | 476 tokens and the first token in 2.33 s |
| memory | the whole file on the GPU, 20.6 GiB | 9.47 GB peak footprint |
| swap added | 6.6 GB (4.6 to 11.2 GB used) | none |

llama.cpp is 2.5 times as fast in decode and pushed 6.6 GB of the other programs into
swap to do it; colibri ran in under half the memory and moved nothing. On its own
container colibri's steady decode is higher than on the GGUF (29.1 tok/s over 1,024
tokens with timers on, 27.9 in [the server record](../qwen36-server-cache-2026-11-28/README.md)):
a GGUF expert is three reads and 15% larger. Against that figure llama.cpp is 1.8 to
1.9 times as fast. `llama-bench` generates from a synthetic prompt and colibri from the
text, so the two decode figures are not the same tokens.

A cache large enough for every expert of the GGUF (20 GiB) made colibri slower in this
short run, 11.99 tok/s: 256 tokens are spent filling it, as the earlier records found.

## 2. Where a token's time goes

`COLI_TIMERS=1`, the model's own container, the default cache, 1,024 tokens
([colibri.txt](colibri.txt)): 33.3 ms a token, of which DeltaNet 6.8, attention 2.1,
the MoE 12.5 (router 2.1, shared expert 2.3, the routed experts' compute 4.1 and their
fetch 4.0), the LM head 1.4, and 10.5 outside the phases: the CPU's own work and the
GPU waiting for it. The hit rate was 96.2%.

So a perfect cache, or a perfect prefetch, would take away at most the 4.0 ms of fetch:
33.3 to 29.3 ms, 30 to 34 tok/s. The rest is how a step is built
([qwen36-metal.md](../../qwen36-metal.md#how-it-is-built)): the GPU is waited for once
a layer, so that the CPU can read which experts the router chose and find their slots,
about 156 batches a token, where llama.cpp, with every expert on the GPU, submits a
token as one piece. Closing that gap means a step that does not come back to the CPU
between layers, which needs the experts' slots addressable from the GPU (a table of
slot offsets the kernels index, the missing ones the only reason to stop). That is an
engine change of its own and is not attempted here. Prefetch by the next layer's
router is already in the graph (`qg_advise_ahead`); a better eviction rule could gain
part of the same 4 ms and no more.

## 3. `QWEN36_EXPERT_NOCACHE=1`

On macOS the engine's request to drop an expert's pages after reading it is a no-op
(`compat.h`), so an expert copied into a cache slot can stay in memory a second time,
in the file cache. The hypothesis was that this is why a cache holding every expert
swapped in [the first record](../qwen36-graph-cache-32g-2026-11-28/README.md), and
that reading through an `F_NOCACHE` descriptor would let such a cache run faster.

One variable, `QWEN36_EXPERT_NOCACHE` (unset against `1`), commit `5ebda597`, the
model's own container, `QWEN_EXPERT_CACHE_BYTES=18133549056` (10,248 slots, every
expert), the 476-token prompt and 1,024 tokens, order B T T B T B, 30 s of rest, the
shards not read before a run (a read would put them in the file cache, which is what
the trial avoids).

| | unset | `QWEN36_EXPERT_NOCACHE=1` |
|---|---|---|
| decode, median of 3 | 24.90 tok/s (21.49–25.96) | 24.79 tok/s (20.49–25.74) |
| swap added by a run | none | none |
| peak memory footprint | 18.74 GB | 18.74 GB |

Outcome: no change; the ranges are the same and wide. The text is the same in all six
runs. Neither arm swapped: the system gave the file cache's pages back on its own (it
fell from 7.9 to 2.5 GB over the runs with nothing done), so the double copy is not
what swapped before. Since that record the slots are cut from heaps, and an 18 GiB
cache now runs without swap here, though no faster than the 8 GiB default (29.1 with
timers, 27.9 in the server record). The switch stays, off by default.
[manifest.json](manifest.json); logs of runs 3 to 6: [baseline.txt](baseline.txt),
[trial.txt](trial.txt).

## What follows

- The default cache and the read path are not where the factor of two is.
- The candidate worth an experiment of its own is a decode step without the per-layer
  wait. Its ceiling here is llama.cpp's figure at llama.cpp's memory; what it would
  keep that llama.cpp does not is a cache smaller than the model.
- The MTP head is the other one: this container has none (`coli setup` downloads the
  model without it), and the graph decodes speculatively when it is there.
