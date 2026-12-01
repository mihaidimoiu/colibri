# Qwen3-Coder-30B-A3B on qwen36's Metal graph, 32 GB M1 Max: 29.6 against 5.1 tok/s

The Metal graph refused a model without a shared expert, so on a Mac Qwen3-Coder ran on
the CPU engine. The commit this record measures takes Qwen3 MoE's shape: every layer
attends (no DeltaNet), no shared expert (the experts' sum adds a buffer of zeros), no
attention output gate (the attention goes to its output projection as it is), the rotary
over the whole head. A model without DeltaNet layers also has no DeltaNet rows, and the
graph's buffers for them, of size zero, could not be made: they are one element now.

## Results

unsloth's `Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf`, the default expert cache
(12 GiB on 32 GB, 4,511 slots for 6,144 experts), 256 tokens, medians of four:

| one variable | baseline | trial | |
|---|---|---|---|
| `COLI_METAL` 0 (the CPU engine) → unset (the graph) | 5.14 tok/s (5.11–5.16) | 29.64 tok/s (29.47–29.73) | ×5.8 |
| `QWEN36_DECODE_AHEAD` 0 → 1, on the graph | 21.74 tok/s (21.72–21.92) | 29.78 tok/s (29.61–29.83) | +37% |

A step on the graph took 24.7 to 24.9 ms ahead and 36.9 to 37.3 ms waiting at every layer.

## Quality

- **Exact mode against the CPU engine.** On this file the graph's exact mode
  (`QWEN36_METAL_EXACT=1`) and the CPU engine's (`COLI_METAL=0 GQ_EXACT=1`, with float keys
  and values, `Q36_KV=f32`) agree on 30 rows of logits within 1.2e-6 to 3.4e-6 of their
  largest value, with the same text. Against the CPU engine's default float16 keys and values
  the graph's exact mode differs by 2e-3 to 3e-2 and turns at row 9, where the CPU's first
  two tokens were 0.003 apart.
- **The two arms of the first series.** Their texts are the same for 207 characters and
  then go on differently ("the Sistine Chapel closes at 16:00" against "is closed on
  Mondays"): fast kernels and float16 keys against the CPU's default arithmetic. Each arm
  gives the same text in every run.
- **The second series** gives the same text in every run of both arms, with the same hits
  and misses.
- **Tests.** `Qwen36CoderGraphTest` writes a GGUF of this shape and `Qwen36CoderContainerGraphTest`
  our int4 container of it: exact mode against the CPU engine within 1e-4 and 2e-4 with the
  same text (prompt and decode, 24 and 300 slots, a prompt of 1600 tokens in batches of 1024
  rows), fast mode within 3e-4 of exact, and a step ahead the same bits as a step that
  waits. With the gate still applied, the first fails by 2.19 of the largest value.

## Method

One binary (`make -C c qwen36 METAL=1` at the commit in the manifests), one variable a
series. A MacBook Pro M1 Max, 32 GB, macOS 27.2.1, other programs open, 11.5 GB of swap in
use and no run adding to it. The prompt is the first 2,048 bytes of
[chat.txt](../qwen36-prefetch-2026-10-18/chat.txt), then 256 greedy tokens, one process a
run: a warm-up, then baseline trial trial baseline baseline trial trial baseline with
20 s of rest ([driver.sh](driver.sh)). The GGUF (17,665,334,432 bytes, the SHA-256 Hugging
Face lists) through a folder of links made by `tools/gguf_import.py --mode link`.

Manifests: [engine](manifest-engine.json), [ahead](manifest-ahead.json) (both pass
`python3 c/experiment_manifest.py`). Logs with local paths replaced: `engine-baseline.txt`,
`engine-trial.txt`, `ahead-baseline.txt`, `ahead-trial.txt`, and the driver's summary
`progress.txt`.

Not measured: the int4 container of Qwen3-Coder on the graph (the tests run its shape), and
Qwen3-Coder with `KV_SLOTS` above 1, where the CPU engine still runs.
