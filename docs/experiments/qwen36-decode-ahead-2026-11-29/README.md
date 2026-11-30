# A decode step in one batch on qwen36's Metal graph: 43.3 against 26.7 tok/s

[The measurement before this](../qwen36-decode-wait-2026-11-29/README.md) found that the
GPU works 19.6 ms of a 36 ms decode step and waits the rest, at the 42 waits a step makes
so that the CPU can read the router's choices and hand the experts' slots to the kernels.
`QWEN36_DECODE_AHEAD=1` removes those waits where it can be done without a miss to stop
for: with every routed expert in the cache, the kernels find a slot by its GPU address in a
table, the step is encoded whole and waits once
([qwen36-metal.md](../../qwen36-metal.md#a-decode-step-ahead-of-its-routers-qwen36_decode_ahead)).

Result: **43.35 against 26.74 tok/s (+62%), the same tokens and the same logits, bit for
bit.** A step takes 20.6 ms instead of 33.9. It holds 22.4 GB instead of 18.7 and starts 8 s
later.

## Method

One variable, `QWEN36_DECODE_AHEAD` (unset against `1`), with
`QWEN_EXPERT_CACHE_BYTES=18133549056` in both arms: 10,248 slots, every routed expert of
the model. A MacBook Pro M1 Max (8 performance and 2 efficiency cores, 32 GB), macOS
27.2.1, Qwen3.6-35B-A3B in the model's own container as `coli setup` leaves it,
`QWEN36_MTP=0`, fast mode, other programs open and 10 to 12 GB of swap in use. The prompt
is the first 2,048 bytes of [chat.txt](../qwen36-prefetch-2026-10-18/chat.txt) (476
tokens), then 1,024 greedy tokens, one process a run: a warm-up, then baseline trial trial
baseline baseline trial trial baseline with 30 s of rest ([driver.sh](driver.sh)).
`QWEN36_WAIT_STATS=1` is on in both arms. Speed is the engine's `Speed:` line, which
counts the prompt's time with the 1,024 tokens'.

The samples ran on the build of commit `17744488` less its check that the table is still
current (`qg_chain_current`, added after them): one run with the check in, 42.70 tok/s and
20.92 ms a step, the same text.

## Result

| | a wait a layer | one batch |
|---|---|---|
| 1,024 tokens after the prompt, median of 4 | 26.74 tok/s (18.62–28.43) | 43.35 tok/s (42.86–43.61) |
| a decode step, median | 33.9 ms (32.4–50.7) | 20.6 ms (20.4–20.9) |
| of which the GPU working | 18.9 ms | 19.2 to 19.7 ms |
| waits a step, batches a step | 42, 83.3 | 2, 2 |
| the CPU not waiting | 2.6 to 3.1 ms | 0.5 ms |
| peak memory footprint | 18.74 GB | 22.43 GB |
| the start (`resident weights loaded`) | 3.2 to 3.6 s | 10.8 to 13.2 s |
| swap added by a run | none | 0.2 to 1.6 GB |

The ranges do not overlap: the slowest run in one batch is half again as fast as the
fastest that waits. In one batch the runs are also alike (42.9 to 43.6), where the arm
that waits moves with whatever else the machine does at its 42 stops (18.6 to 28.4, its
kernel time 4 to 22 ms a step).

The decode alone is 1000 / 20.6 = 48.5 tok/s; llama.cpp's on this machine is 52.4
([the baseline record](../qwen36-vs-llamacpp-2026-11-29/README.md)), with the whole model
on the GPU as here.

The text is the same in the eight timed runs and the warm-up
(`49373179ba3b...`), and the logits of 256 tokens written with `DUMP` are the same bytes in
both arms (254,279,680 bytes, `2d88a282c1fb...`, [progress.txt](progress.txt)). The
graph's tests hold a chained step to the same logits as a step that waits in exact and in
fast mode, and a serve session to the same answers (`test_a_decode_step_in_one_batch`,
`test_a_decode_step_in_one_batch_in_a_session`); the kernels' test holds
`q36_expert_*_tab` to the bits of `q36_expert_gate_up` and `q36_expert_down`.

Logs: [baseline.txt](baseline.txt), [trial.txt](trial.txt); [manifest.json](manifest.json).

## What it costs

- **Memory.** Every expert is read and stays: 22.4 GB of footprint against 18.7 for the
  same cache filled as the run goes. On this 32 GB machine, with other programs open, a
  run in one batch pushed 0.2 to 1.6 GB of them into swap. The default cache (8 GiB)
  decodes at 25 to 29 tok/s in 10 to 12 GB.
- **The start.** 18 GB read in 8 to 13 s with the file cache warm, before the first prompt.
- **What it leaves out**: a GGUF, the MTP head, `QWEN36_FAST_EXPERTS`, `QWEN36_PREFETCH`,
  macOS before 15.

## What is left

The same step with a cache smaller than the model: layers submitted ahead until an expert
that is not cached stops them. The table and its kernels are what that needs (a choice
without a slot already raises a flag); what it adds is making the layers after a miss do
nothing and resuming from the layer that missed. The measurement's estimate for it, 37
tok/s with the 8 GiB cache, stands untested.
