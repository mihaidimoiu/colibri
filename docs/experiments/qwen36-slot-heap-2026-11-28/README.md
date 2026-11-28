# The expert cache's slots cut from Metal heaps: a larger cache now pays (qwen36, M1 Max)

[The record before this one](../qwen36-graph-cache-32g-2026-11-28/README.md) found that
a larger expert cache made qwen36's Metal graph slower on a 32 GB M1 Max, with the loss
outside the timed phases of a step, and left open what grows with the cache. This
record finds it and removes most of it.

> **Corrected by [the next record](../qwen36-server-cache-2026-11-28/README.md).** The
> first of the two costs below is not a cost of memory the GPU reads for the first
> time: it is the system finding memory while the cache fills, and it is there only
> when less memory is free than the cache takes, as it was in every run here (the
> shards are read before each). With the memory free a large cache loses nothing on a
> short answer. The measurements of this record stand; that reading of them does not.

## What grows

Every slot of the expert cache was a Metal buffer of its own
(`q36_tensor_new`, `qwen_slot_storage`). A decoded token is about 156 batches
submitted to the queue, and each batch has a part in the kernel before the GPU
starts on it. A temporary line in `q36_gpu_sync` added up
`kernelEndTime - kernelStartTime`, the wait between the kernel and the GPU, and
`GPUEndTime - GPUStartTime` for every batch (the line is not in the code; the numbers
below are from single runs with it, 1,024 tokens):

| | kernel, ms a batch | first 16,000 batches | after them |
|---|---|---|---|
| default cache, 1,213 buffers | 0.026 | 0.031 | 0.026 |
| 8 GiB, 4,854 buffers | 0.072 | 0.179 | 0.061 |
| 8 GiB, slots cut from heaps (of 256 MiB in this run) | 0.048 | 0.292 | 0.021 |

The GPU's own time a batch is the same in all three (0.12 to 0.13 ms). So there are
two costs, and the 256 tokens of the earlier record sat inside the first:

1. **Memory the GPU reads for the first time costs once.** While the cache fills,
   the kernel's part of a batch is several times its steady value, with a buffer a
   slot and with heaps alike. With 4,854 slots the cache is still filling after 256
   tokens; with 1,213 it is full before the prompt ends.
2. **The kernel's part of every batch grows with the buffers the process holds,**
   whether the batch reads them or not: more than twice the default's with four
   times the buffers, once the cache is full, at every one of the 156 batches of a
   token.

The second is what this change removes: the slots are cut from shared heaps of
64 MiB (`q36_tensor_new_pooled`), a few resources to the kernel whatever the cache's
size. `QWEN36_SLOT_HEAP=0` gives every slot its own buffer again. The first stays.

## Measured

One variable, `QWEN36_SLOT_HEAP` (0 against unset), one binary (commit a18fe754,
`make -C c qwen36 METAL=1 ARCH=native`), the machine, model and prompt of the record
before (a MacBook Pro M1 Max with 32 GB, Qwen3.6-35B-A3B as `coli setup` leaves it,
the first 2,048 bytes of [chat.txt](../qwen36-prefetch-2026-10-18/chat.txt), 476
tokens), then 1,024 greedy tokens so that the cache fills within the run. One warm-up,
then baseline trial trial baseline baseline trial trial baseline, the shards read and
60 s of rest before each run ([driver.sh](driver.sh)). Speed is the engine's `Speed:`
line; medians of 4, min–max in brackets.

| expert cache | a buffer a slot | slots from heaps | change |
|---|---|---|---|
| 8 GiB (4,854 slots) | 19.705 tok/s (19.20–20.34) | 25.130 tok/s (24.81–25.21) | +27.5% |
| default, 2 GiB (1,213 slots) | 21.135 tok/s (21.07–21.50) | 21.185 tok/s (21.16–21.58) | +0.2% |

At 8 GiB the ranges do not overlap: an improvement
([manifest-8g.json](manifest-8g.json)). At the default size nothing moves: no-change
([manifest-def.json](manifest-def.json)). The 1,024 tokens' text is the same in all
24 runs and the logits of every token are the same bits with a buffer a slot and with
heaps ([output.txt](output.txt), the hashes in the manifests). No run added more than
0.1 GB of swap. Raw logs: `baseline-<series>.txt`, `trial-<series>.txt`.

With `COLI_TIMERS=1`, one more run each ([timers.txt](timers.txt)), per decoded token:

| | 8 GiB, a buffer a slot | 8 GiB, heaps | default, a buffer a slot | default, heaps |
|---|---|---|---|---|
| `step()` in all | 47.6 ms | 36.5 ms | 45.3 ms | 45.6 ms |
| outside the phases | 20.0 ms | 13.0 ms | 11.4 ms | 11.1 ms |
| expert kernel's fetch | 7.66 ms | 4.46 ms | 14.91 ms | 15.33 ms |

## What it means for the cache's size

With the heaps, 8 GiB against the default over these 1,024 tokens is 25.13 against
21.19 tok/s, 19% faster, where before it was 7% slower (19.71 against 21.14). The hit
rate is 93.7% against 62.5%. The two series ran one after the other, not
interleaved, so that comparison is two medians side by side and not a manifest.

It does not make a larger cache the better default:

- The first cost is still there. The record before measured 256 tokens, where 8 GiB
  was 31% slower than the default; a single run with the heaps on that length gave
  15.1 tok/s against 17.8 for the default, still slower. A short answer on a large
  cache that is not full yet loses.
- The time to the first token is 3.7 to 4.4 s at 8 GiB against 2.1 to 2.4 s at the
  default, with a buffer a slot and with heaps alike: the prompt fills more slots.
- 8 GiB takes 12.7 GB of footprint against 6.1 GB, and 18 GiB pushed this machine
  into swap in the record before. The heaps add 0.26 GB at 8 GiB and nothing
  measurable at the default.
- A server that stays up fills its cache once, which is the case a larger cache now
  suits; that was not measured here (each run is a new process).

The default (a sixteenth of the RAM) is left as it is. What is not looked at: making
the first cost smaller or paying it at the start, a cold file cache, another machine.
One prompt, one model, other programs open.
