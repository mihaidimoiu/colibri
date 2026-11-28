# A larger expert cache for qwen36's Metal graph on a 32 GB M1 Max: slower

The Metal graph's expert cache defaults to a sixteenth of the RAM (`c/qwen36.c`,
`QWEN_EXPERT_CACHE_BYTES` unset). On a 32 GB machine that is 2 GiB, 1,213 of the
model's 10,240 routed experts, although all 18.1 GB of them would fit in the RAM.
Every earlier record of this cache is from an 8 GB M1. This one asks whether a larger
cache is faster on 32 GB. It is not: 8 GiB is 31% slower and 18 GiB is slower too and
pushes the machine into swap. The default holds here.

One variable, `QWEN_EXPERT_CACHE_BYTES`, with one binary (`make -C c qwen36 METAL=1
ARCH=native`, commit 36026329) and no code change. A MacBook Pro M1 Max (8 performance
and 2 efficiency cores, 32 GB), macOS 27.2.1, Qwen3.6-35B-A3B in Colibri's qwen36
container as `coli setup` leaves it: 22 GB of safetensors and nothing beside them (no
`canonical.qc`, no `experts.qc`, no MTP head). Other programs were open throughout.

## Method

The prompt is the first 2,048 bytes of
[chat.txt](../qwen36-prefetch-2026-10-18/chat.txt) (476 tokens), from an empty state,
then 256 greedy tokens. Each run is a new process:

```
cat $SNAP/model-*.safetensors > /dev/null
/usr/bin/time -l env -i PATH=/usr/bin:/bin HOME=$HOME SNAP=$SNAP N_NEW=256 \
    QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 [QWEN_EXPERT_CACHE_BYTES=...] ./qwen36 8 8 prompt.txt
```

`QWEN36_MTP=0` leaves the drafts out, `QWEN36_PROMPT_ROWS=1024` keeps the prompt's
batching the same whatever the memory pressure. The shards are read before every run,
so the file cache is warm and no number here is a cold one. Speed is the engine's
`Speed:` line over the 256 tokens. One warm-up run, then baseline trial trial baseline
baseline trial trial baseline, 60 s of rest before each ([driver2.sh](driver2.sh)).

## 8 GiB against the default

| | default (2 GiB, 1,213 slots) | 8 GiB (4,854 slots) | change |
|---|---|---|---|
| decode, median of 4 | 18.805 tok/s (17.56–18.93) | 12.940 tok/s (12.11–13.27) | −31.2% |
| time to first token, median | 2.098 s (2.086–2.616) | 3.907 s (3.711–4.257) | +86% |
| expert cache hit rate | 57.3% | 85.0% | |
| peak memory footprint | 6.07 GB | 12.39 GB | |
| swap added by a run | none | none | |

The ranges do not overlap: the slowest default run is faster than the fastest 8 GiB
one. The generated text is the same in every run of both arms and the logits of the
256 tokens are the same bits in both ([output.txt](output.txt), the hashes in
[manifest-8g.json](manifest-8g.json)). Outcome: regression. Raw logs:
[baseline.txt](baseline.txt), [trial.txt](trial.txt).

## Where the time goes

One more run per arm with `COLI_TIMERS=1`, kept out of the samples
([timers.txt](timers.txt)), per decoded token:

| | default | 8 GiB |
|---|---|---|
| the phases together (DeltaNet, attention, MoE, LM head) | 35.1 ms | 36.7 ms |
| of which the expert kernel's fetch | 16.63 ms | 15.04 ms |
| `step()` in all | 46.4 ms | 64.8 ms |
| outside the phases | 11.3 ms | 28.1 ms |

Two things stand out. The misses fall by almost two thirds (37,707 to 13,236) and the
fetch time by a tenth: with the shards in the file cache a miss is a copy from RAM,
and it is not what a decode step waits for here. And the whole loss is outside the
timed phases, 17 ms a token more with four times the slots. What in `step()` grows
with the cache's size was not looked for in this record.
[The next record](../qwen36-slot-heap-2026-11-28/README.md) found it: the kernel's
part of every batch grows with the Metal buffers the process holds, a slot was a
buffer, and memory the GPU reads for the first time costs once, which these 256
tokens sat inside. With the slots cut from heaps a larger cache pays on a longer
answer. The prompt costs
more as well: its MoE phase takes 2,182 ms against 1,073.

## 18 GiB: one run, then stopped

The first series had a third arm, `QWEN_EXPERT_CACHE_BYTES=18133549056` (every
expert, 10,248 slots; [driver.sh](driver.sh)). Its first run decoded at 13.26 tok/s
against 17.75 for the default run before it, with a hit rate of 91.3% and 4.92 s to
the first token, and the system's swap in use went from 1.77 GB to 7.38 GB during it
(the process peaked at 15.9 GB of footprint with 22 GB of shards in the file cache
and other programs open). The series was stopped there: a run that writes swap
measures the pager. It is one sample, so it has no manifest; its log is
[full-cache-18g.txt](full-cache-18g.txt). The second series above started after it,
with that swap still in use, which is why it does not reuse the first series'
default run (17.75 tok/s then, 18.8 after).

## What this does and does not say

- On this machine class the default of a sixteenth of the RAM is the right one for
  the Metal graph, and `QWEN_EXPERT_CACHE_BYTES` above it is a loss at 8 GiB and at
  18 GiB.
- It says nothing of a cold file cache or of a machine whose RAM cannot hold the
  shards: there a miss is a read from the SSD and the balance may differ (the 8 GB
  records).
- One prompt, one model, one machine, other programs open. The gap (31%) is far
  outside the spread of the runs (7% for the default, 9% for 8 GiB).
- With `experts.qc` beside the model a miss is cheaper still, which would favour the
  small cache further; that was not run.
