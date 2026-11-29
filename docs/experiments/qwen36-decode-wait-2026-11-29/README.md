# Where a decode step's time goes on qwen36's Metal graph: the GPU is idle 45% of it

A measurement, not a change. [The baseline record](../qwen36-vs-llamacpp-2026-11-29/README.md)
found llama.cpp at 52.4 tok/s on this machine against the Metal graph's 25 to 29, and
that the experts read from disk are not the difference. This asks how much of a decode
step the GPU spends working, to know what a step that does not wait at every layer
could gain before building one.

`QWEN36_WAIT_STATS=1` (branch `exp/decode-no-wait`) keeps every batch the engine
commits until the next wait and adds up, for plain decode steps: the GPU's own time on
the batches (`GPUEndTime - GPUStartTime`), the kernel's time scheduling them, the time
the CPU stood in `waitUntilCompleted`, and the step's wall time. MacBook Pro M1 Max,
32 GB, macOS 27.2.1, Qwen3.6-35B-A3B in the model's own container, the default cache
(8 GiB), `QWEN36_MTP=0`, a 476-token prompt and 1,024 tokens, other programs open.
Every run and its line: [runs.txt](runs.txt).

## A step

The runs agree (the first is 4 ms slower in its waits and is left out of the ranges of
the table, which are the measurement's and the first probe's baseline runs; the same
text in every run):

| per decode step | ms |
|---|---|
| wall time | 35.6 to 36.4 |
| the GPU working on the step's batches | 19.5 to 19.7 |
| the GPU idle | 15.9 to 16.7 |
| the CPU waiting for the GPU | 28.6 to 29.1, in 42 waits |
| the CPU not waiting (routing, cache lookups, encoding, the experts' reads) | 6.9 to 7.6 |
| batches committed | 91.7 |
| the kernel's own time for them | 4.5 to 4.9 |

The measurement costs nothing visible: 25.18 tok/s with it off against 25.19 and 25.40
with it on.

Two things follow.

**The GPU's 19.6 ms is llama.cpp's step.** 1000 / 19.6 is 51 tok/s, and llama.cpp
measured 52.4 here. The kernels are not slower than its; the whole difference is the
16 ms a step the GPU waits.

**The idle time has two parts.** About 7 ms is the CPU doing its own work between
waits with nothing queued behind it. The other 9 ms is inside the waits: the CPU
stands 28.8 ms for 19.6 ms of GPU work, 0.2 ms lost at each of the 42 waits. The two
probes below say what it follows: the waits, not the batches, and not the thread.

## Two probes that changed nothing

Two runs a side each, the code of neither kept.

**The thread awake.** If the 9 ms were the waiting thread being woken late, watching the
batch's status with the thread awake (for up to 2 ms before sleeping) would recover it:
36.46 and 36.68 ms a step against 36.15 and 36.35. No change.

**Fewer batches.** If it were a cost of each batch committed, committing fewer would
recover part of it. A decode layer commits the shared expert as a batch of its own so
that it runs while missing experts are read; with every expert of the layer cached
there is nothing to read, and the batch can go out with the next. That took the batches
from 91.7 to 61.4 a step and the kernel's time from about 4.4 to 3.8 ms: 35.66 and 35.39
ms a step against 34.97 and 35.78. No change.

So the 0.2 ms belongs to a wait: each time the queue runs empty and the GPU is given
work again, whatever the number of batches before the next stop.

## What it says about a step without the per-layer wait

- The ceiling is 19.6 ms, 51 tok/s, with every expert in memory: llama.cpp's speed at
  llama.cpp's memory.
- With the cache smaller than the model a step still stops at a miss. At this run's
  93.7% hit rate a layer's eight experts are all cached about 6 times in 10, so layers
  could be submitted about two and a half at a time on average, and the 42 waits would
  fall to about 17. At 0.2 ms a wait that is 5 ms, and if half of the CPU's 7 ms can run
  while the GPU works ahead, a step would be about 27 ms: 37 tok/s, 45% over today. That
  is an estimate from these totals, not a measurement.
- So the gain is worth building for, and only a step with fewer waits gets it: the two
  cheaper changes above do not.

What the totals do not show: how the 7 ms of CPU time splits between the reads of
missing experts (4.0 ms a step in the baseline record's timers) and the rest, which
decides how much of it a step that runs ahead can hide.
