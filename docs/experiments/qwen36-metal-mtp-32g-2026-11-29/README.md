# The MTP head on qwen36's Metal graph, 32 GB M1 Max: no change

`coli setup` downloads Qwen3.6-35B-A3B without its multi-token-prediction head, and
the Metal graph decodes speculatively when the container has one
([qwen36-metal.md](../../qwen36-metal.md#speculative-decoding)). This record adds the
head to the setup's container and asks whether decode is faster with it on this
machine. It is not: 22.57 against 22.99 tok/s, medians of four, with ranges that
overlap, although 84% of the drafts it verified were accepted.

## The head

The head's 19 tensors are in two shards of `Qwen/Qwen3.6-35B-A3B`
(`model-00025-of-00026.safetensors`, 3.6 GB, and `model-00026-of-00026.safetensors`,
2.1 GB; `model.safetensors.index.json` names them). With those, `config.json` and the
index in one folder:

```
python3 c/tools/convert_qwen36.py --model <that folder> --mtp-only \
    --base-container ~/colibri-models/qwen36-35b --out <new folder>
```

writes `model-mtp.safetensors` (532 MB) into a new folder of links to the base
container. The converter needs `torch` and `safetensors`.

## Method

One variable, `QWEN36_MTP` (`0` against `1`, the default with a head), one binary
(`make -C c qwen36 METAL=1`, the C sources of commit `7e1bde83`), the container above,
the default expert cache (8 GiB), fast mode. A MacBook Pro M1 Max, 32 GB, macOS 27.2.1,
other programs open, 7.8 to 8.0 GB of swap in use and no run adding to it. The prompt is
the first 2,048 bytes of [chat.txt](../qwen36-prefetch-2026-10-18/chat.txt) (476
tokens), then 1,024 greedy tokens, one process a run: one warm-up, then baseline trial
trial baseline baseline trial trial baseline with 30 s of rest ([driver.sh](driver.sh)).
The shards are not read before a run.

## Result

| | `QWEN36_MTP=0` | `QWEN36_MTP=1` |
|---|---|---|
| decode, median of 4 | 22.99 tok/s (17.23–24.11) | 22.57 tok/s (20.10–25.98) |
| forwards for 1,023 tokens | 1,023 | 712 (1.44 tokens a forward) |
| drafts verified, accepted | | 370, 311 (84.1%); 341 below the confidence 0.6 left out |
| expert cache hit rate | 93.7% | 91.7% |
| peak memory footprint | 12.69 GB | 12.82 GB |

Outcome: no change (−1.8%, inside the spread). The head saves 30% of the forwards, and
a verify of two rows costs about what it saves here: each verify reads two tokens'
experts, the hit rate falls two points, and the per-layer wait of a step
([the baseline record](../qwen36-vs-llamacpp-2026-11-29/README.md)) is paid by a verify
as by a step.

The text: in fast mode a verify runs its two rows through the batch kernels, so its
logits are not a plain step's to the last bit, and the two arms' texts part at a near
tie after 157 characters ("the least crowded" against "the quietest",
[output.txt](output.txt)); each arm's text is the same in all its runs. In exact mode
(`QWEN36_METAL_EXACT=1`, 128 tokens, one run a side) the text is the same with and
without the head, as the graph's tests require.

Runs: [progress.txt](progress.txt); logs: [baseline.txt](baseline.txt),
[trial.txt](trial.txt); [manifest.json](manifest.json).

Not measured: a longer context, code or another language (the head drafts among the
first 32,768 token ids), a serve session, or `QWEN36_MTP_MIN_P` other than 0.6.
