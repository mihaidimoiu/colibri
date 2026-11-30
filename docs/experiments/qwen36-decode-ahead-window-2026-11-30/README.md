# A decode step ahead of its routers with a cache smaller than the model: +3.4% at 8 GiB, +26% at 12 GiB

[The record before this](../qwen36-decode-ahead-2026-11-29/README.md) made a decode step
one batch when the cache holds every expert: 43.3 against 26.7 tok/s, at 22.4 GB. This one
does it with the cache the machine has. `QWEN36_DECODE_AHEAD=1` with a cache smaller than
the model sends the layers out a window at a time; a choice whose expert is not cached sets
a gate from the kernel, every kernel encoded after it returns at once, and after the
window's wait the CPU takes that layer's experts as a step that waits does and goes on
([qwen36-metal.md](../../qwen36-metal.md#a-decode-step-ahead-of-its-routers-qwen36_decode_ahead)).

Result, the same tokens and logits as without it:

| cache | a wait a layer | ahead | change | steps stopped by a miss |
|---|---|---|---|---|
| default, 8 GiB (4,854 slots) | 25.69 tok/s (23.25–25.93) | 26.56 tok/s (26.05–27.18) | +3.4% | 9.9 a step |
| 12 GiB (7,281 slots) | 25.34 tok/s (24.73–25.78) | 31.95 tok/s (31.32–32.30) | +26.1% | 2.3 a step |

In both series the ranges do not overlap. At 12 GiB the cache alone gains nothing over 8
GiB (25.3 against 25.7), as [the first record](../qwen36-graph-cache-32g-2026-11-28/README.md)
found: a step still waits 42 times. Ahead, the larger cache is what pays: fewer misses
stop a step, and 12 GiB gives 24% over the default setup at 4.2 GB more of footprint.

## Method

One variable, `QWEN36_DECODE_AHEAD` (unset against `1`, the window chosen by each
layer's recent misses, at most 8 layers), commit `e19b4ab0`. Two series: the default cache
(8 GiB on 32 GB) and `QWEN_EXPERT_CACHE_BYTES=12884901888`. MacBook Pro M1 Max, 32 GB,
macOS 27.2.1, Qwen3.6-35B-A3B in the model's own container, `QWEN36_MTP=0`, fast mode,
`QWEN36_WAIT_STATS=1` in both arms, other programs open, 7.8 GB of swap in use and no run
adding to it. The first 2,048 bytes of [chat.txt](../qwen36-prefetch-2026-10-18/chat.txt)
(476 tokens), then 1,024 greedy tokens, one process a run: a warm-up, then B T T B B T T B
with 30 s of rest ([driver.sh](driver.sh)). Speed is the engine's `Speed:` line.

## A step

| per decode step | 8 GiB, waits | 8 GiB, ahead | 12 GiB, waits | 12 GiB, ahead |
|---|---|---|---|---|
| wall | 34.7–38.7 ms | 33.0–34.2 ms | 34.8–36.9 ms | 27.4–27.9 ms |
| GPU working | 19.8 ms | 22.7–22.9 ms | 19.1–19.7 ms | 19.7–19.9 ms |
| waits | 42 | 16.0 | 42 | 7.7 |
| batches | 91.7 | 35.5 | 84.2 | 12.2 |
| CPU not waiting | 6.7–8.0 ms | 7.5–8.5 ms | 3.3–3.7 ms | 5.4–6.0 ms |

At 8 GiB the waits fall from 42 to 16 but the GPU works 3 ms more a step: the layers
encoded behind a miss still go out, each kernel starting only to return, and almost ten
layers a step miss. That cost eats most of the gain. At 12 GiB a step misses 2.3 times and
the extra GPU time is gone.

The text is the same in all 18 runs (`49373179ba3b...`), and the logits of 256 tokens
written with `DUMP` are the same bytes with and without it (`2d88a282c1fb...`,
[progress.txt](progress.txt)). The graph's tests hold it to the same logits and the same
hits and misses as a step that waits, for windows of 1 to 8 layers, both modes, two cache
sizes (`test_a_decode_step_ahead_with_a_small_cache`).

Logs: [8g-baseline.txt](8g-baseline.txt), [8g-trial.txt](8g-trial.txt),
[12g-baseline.txt](12g-baseline.txt), [12g-trial.txt](12g-trial.txt); manifests
[manifest-8g.json](manifest-8g.json), [manifest-12g.json](manifest-12g.json).

## Windows tried before the series

Single runs at 8 GiB, the same build less the adaptive window: a fixed window of 2, 3, 4
and 6 layers gave 25.9, 26.9, 27.2 and 26.3 tok/s against 25.2 and 25.0 without; at 12 GiB
windows of 4 and 8 gave 33.7 and 34.5 and the adaptive one 33.3; at 14 GiB the adaptive
one 35.9. The adaptive window is the default because no fixed one is best at every size.

## What is left

- The cost behind a miss: a kernel after the gate still starts. Ending the batch at the
  first layer likely to miss (the adaptive window does it for layers that miss often)
  is as far as this goes without skipping the dispatches themselves, which Metal's
  indirect command buffers could do.
- Whether to turn it on by default, and whether the default cache on 32 GB should be 12
  GiB with it. Both are measured here on one machine.
