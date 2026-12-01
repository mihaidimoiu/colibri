# A decode step ahead of its routers on a GGUF, 32 GB M1 Max: faster, and steadier

`QWEN36_DECODE_AHEAD` sends a decode step of qwen36's Metal graph out a window of layers
at a time, the experts' kernels finding their slots in a table, until an expert is not
cached ([qwen36-metal.md](../../qwen36-metal.md#a-decode-step-ahead-of-its-routers-qwen36_decode_ahead)).
A GGUF's experts have kernels of their own, so the first version left a GGUF to the step
that waits at every layer. Commit `aaa20321` adds table versions of them
(`q36_expert_gate_up_gq_tab`, `q36_expert_down_gq_tab` and the fast mode's lane kernels,
the file's `.scale` factors from a table by key) and the gate to the GGUF matrix kernels.
This record asks whether a GGUF then decodes faster. It does, in both series:

| unsloth Qwen3.6-35B-A3B-UD-Q4_K_M, 12 GiB cache | a wait a layer | ahead | |
|---|---|---|---|
| 1,024 tokens, median of 4 | 17.75 tok/s (17.53–23.32) | 26.73 tok/s (26.49–26.92) | +51% |
| 256 tokens, median of 4 | 4.54 tok/s (3.47–7.90) | 16.87 tok/s (16.83–16.96) | ×3.7 |

The same text in every run of a series and the same logits, bit for bit (a DUMP of 256
tokens, `n1024-dump.txt`), with the same hits and misses.

## Read with care: the baseline is unsteady here

Most of the difference is not the waits this mode removes but the time macOS spends on
each batch before the GPU runs it (`kernel` in the `[wait-stats]` lines, a command
buffer's `kernelEndTime - kernelStartTime`). A step that waits commits 87 batches; this
mode commits 20 to 22. On this machine, with 11 GB of swap in use from other programs,
that time was 7 to 21 ms a step for the step that waits over 1,024 tokens and 78 to 239 ms
over 256 tokens, against about 1 ms ahead.

The trial arm was steady in every run (16.8–17.0 and 26.5–26.9 tok/s). The baseline was
not: in two probes before this record, with the same binary and settings but 256 tokens
and no rest between runs, a step that waits spent 4 ms a step there and decoded 19.4 to
20.7 tok/s, against 16.3 to 16.4 ahead. So:

- over a short answer, with the cache still filling (34 misses a step), a step that waits
  can be faster when macOS handles its batches quickly: a miss stops a window, and the
  GPU then sits idle while the CPU reads the expert, where a step that waits reads it
  while the GPU computes the experts it holds;
- over a long answer (13 misses a step) the mode is faster than the best baseline run
  (26.5 against 23.3 tok/s);
- the mode does not show the per-batch cost at all.

A GGUF's experts are larger than the container's (2,039,808 bytes a slot against
1,769,472), so 12 GiB holds 62% of them against 71% of the container's experts.

That the residency set is what spares the trial arm (it keeps the slot heaps resident for
the queue, and is attached only with this mode on) is a guess this record does not test.
If it holds, attaching it without the mode (the MTP head, `QWEN36_DECODE_AHEAD=0`) would
help there too.

## Method

One variable, `QWEN36_DECODE_AHEAD` (`0` against `1`), one binary (`make -C c qwen36
METAL=1` at commit `aaa20321`), `QWEN_EXPERT_CACHE_BYTES=12884901888` in both arms,
`QWEN36_MTP=0`, fast mode. A MacBook Pro M1 Max, 32 GB, macOS 27.2.1, other programs
open, 11.1 to 11.3 GB of swap in use and no run adding more than 0.2 GB to it. The prompt
is the first 2,048 bytes of [chat.txt](../qwen36-prefetch-2026-10-18/chat.txt) (476
tokens), then 1,024 ([driver.sh](driver.sh)) or 256 ([driver-256.sh](driver-256.sh))
greedy tokens, one process a run: one warm-up, then baseline trial trial baseline
baseline trial trial baseline with 30 s of rest. The file is a colibri-gguf-v1 folder of
links to unsloth's `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22,134,528,992 bytes), not read
before a run.

Manifests: [manifest-n1024.json](manifest-n1024.json),
[manifest-n256.json](manifest-n256.json) (`python3 c/experiment_manifest.py` passes
both). Logs, local paths replaced: `n1024-baseline.txt`, `n1024-trial.txt`,
`n256-baseline.txt`, `n256-trial.txt`, the drivers' summaries `n1024-progress.txt` and
`n256-progress.txt`.

## Result

The mode is on by default for a GGUF too, as for the container, and the default cache is
three eighths of the RAM from 32 GB up for both. `QWEN36_DECODE_AHEAD=0` gives back a
step that waits and a quarter of the RAM.
