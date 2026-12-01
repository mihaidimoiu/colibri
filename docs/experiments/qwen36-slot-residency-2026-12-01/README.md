# The expert cache resident for the GPU queue, 32 GB M1 Max: +13% to ×2.2 for a step that waits

The Metal graph's expert cache is cut from shared heaps of 64 MiB. A decode step ahead of
its routers (`QWEN36_DECODE_AHEAD`) keeps those heaps in a residency set on the queue,
since its kernels find their slots by address and nothing binds them. A step that waits at
every layer binds its slots batch by batch and asked for nothing more, and the GGUF record
([qwen36-gguf-decode-ahead-2026-12-01](../qwen36-gguf-decode-ahead-2026-12-01/README.md))
saw macOS spend 4 to 239 ms of such a step on its 87 batches before the GPU ran them (a
command buffer's `kernelEndTime - kernelStartTime`), against about 1 ms ahead.

Commit `dd4be6bf` puts the heaps in the residency set at the start whether or not a step
goes ahead (`QWEN36_SLOT_RESIDENCY`, on unless `0`; a heap made later joins it). This
record measures that, and then measures again whether a step ahead is still faster than a
step that waits now that both have the set.

## Results

12 GiB of expert cache in every run, medians of four:

| series | one variable | baseline | trial | |
|---|---|---|---|---|
| GGUF, 256 tokens, a step that waits | `QWEN36_SLOT_RESIDENCY` 0 → on | 9.89 tok/s (8.19–13.23) | 22.01 tok/s (21.74–22.19) | ×2.2 |
| container, 1,024 tokens, a step that waits | `QWEN36_SLOT_RESIDENCY` 0 → on | 25.28 (25.08–25.44) | 28.69 (28.59–28.89) | +13.5% |
| container, 1,024 tokens, the set on | `QWEN36_DECODE_AHEAD` 0 → 1 | 28.69 (28.67–29.00) | 36.65 (36.63–36.72) | +27.7% |
| GGUF, 256 tokens, the set on | `QWEN36_DECODE_AHEAD` 0 → 1 | 21.88 (21.64–22.16) | 23.89 (23.79–24.20) | +9.2% |
| GGUF, 1,024 tokens, the set on | `QWEN36_DECODE_AHEAD` 0 → 1 | 26.58 (26.53–26.68) | 30.03 (29.80–30.27) | +13.0% |

The same text in every run of a series, the same hits and misses in both arms, and with
and without the set the same logits, bit for bit (a DUMP of 256 tokens of the container,
`dump.txt`, the same SHA-256 as the window record's).

With the set, macOS's part of a waiting step fell from 247 to 2.5 ms on the GGUF and from
3.5–7.5 to under 1 ms on the container (the `kernel` figure of the `[wait-stats]` lines).
A step ahead stays faster than a step that waits with the set too, so both stay on by
default: on the container 36.6 tok/s against 25.3 for the step that waited without the set,
the default before this fork's work on the waits.

The GGUF's short series depends on the file cache. The GGUF record's trial arm decoded 256
tokens at 16.9 tok/s, the same binary's kernels here at 23.9, with the same misses: the
CPU's own part of a step was 19.2 ms there and 5.8 here, the misses read from the SSD there
and from the file cache here after the runs before. Both arms of a series share the state.

## Method

One binary (`make -C c qwen36 METAL=1` at commit `dd4be6bf`), one variable a series,
`QWEN_EXPERT_CACHE_BYTES=12884901888`, `QWEN36_MTP=0`, fast mode. A MacBook Pro M1 Max,
32 GB, macOS 27.2.1, other programs open, 11.6 to 11.7 GB of swap in use and no run adding
more than 0.1 GB to it. The prompt is the first 2,048 bytes of
[chat.txt](../qwen36-prefetch-2026-10-18/chat.txt) (476 tokens), then 256 or 1,024 greedy
tokens, one process a run: a warm-up, then baseline trial trial baseline baseline trial
trial baseline with 20 s of rest, the five series one after the other
([driver.sh](driver.sh)). The container is the one `coli setup` downloads; the GGUF is
unsloth's `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` through a colibri-gguf-v1 folder of links.

Manifests, each passing `python3 c/experiment_manifest.py`:
[res-gguf-256](manifest-res-gguf-256.json), [res-cont-1024](manifest-res-cont-1024.json),
[ahead-cont-1024](manifest-ahead-cont-1024.json),
[ahead-gguf-256](manifest-ahead-gguf-256.json),
[ahead-gguf-1024](manifest-ahead-gguf-1024.json). Logs with local paths replaced: a
`-baseline.txt` and a `-trial.txt` a series, `progress.txt` (the driver's summary) and
`dump.txt`.
