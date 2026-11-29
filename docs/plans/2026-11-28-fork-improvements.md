# Fork improvements: tracking plan (2026-11-28)

Four changes, done in order and committed straight to this fork's `main` (no pull
requests). Tick a box when the item is committed and pushed.

Test machine: Apple M1 Max, 10 cores, 32 GB, macOS. The only engine practical to run
here is `qwen36`.

## Ground rules

- Each item ends with `make -C c check` green before it is pushed.
- Zero compiler warnings (the upstream rule in `CONTRIBUTING.md`).
- Upstream `dev` (`JustVugg/colibri`, 423 commits ahead on 2026-11-28) is merged into
  `main` first, so the work sits on current upstream code and all four findings were
  checked there.
- The Qwen3.6-35B weights are not on this machine yet. Real-model checks need about
  23 GB of download (`Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64`) plus about 19 GB of
  generated `canonical.qc` / `experts.qc`.

## Progress

- [x] 0. Baseline: `make -C c check` passes on the untouched tree (3,844 Python tests, 685 skipped; 107 compiler warnings from Apple clang 21 before any change here)
- [x] 1. Stale docs and flags
- [x] 2. Metal in macOS setup
- [x] 3. `POST /v1/embeddings` for qwen36
- [x] 4. Performance experiment: Metal graph expert cache on 32 GB (a regression: the default holds)
- [x] 5. Follow-ups: why a larger cache was slower, the heap fix, the Metal graph test
- [x] 6. The warm-up cost (no engine fix: it is the system's memory state) and the server case (+31% with 8 GiB)
- [x] 7. The default expert cache on 32 GB and up: a quarter of the RAM

## 1. Stale docs and flags

- [x] **OLMoE CUDA.** `docs/gpu-parity.md` says "no CUDA path" (table row and bullet),
  but `c/Makefile` links the CUDA chain into `olmoe` and `docs/cuda.md` ("OLMoE on the
  card") measures it. Point the cell and the bullet at `cuda.md`; no number invented
  for this page's method.
- [x] **Inkling tools.** Inkling v1 answers HTTP 400 to tools; Inkling-2 renders and
  parses them (`render_chat_inkling2`, `parse_inkling2_tool_calls` in
  `c/openai_server.py`).
  - [x] `c/family_registry.py`: `tools=True` for the inkling family, with a comment that
    v1 checkpoints refuse. The flag is descriptive only (it feeds `public_metadata`).
  - [x] `c/tests/test_family_registry.py`
    (`test_tools_capability_matches_what_the_renderer_actually_does`): a family
    supports tools when any of its renderers accepts them.
  - [x] `docs/api.md` tool table and the HTTP 400 paragraph, `docs/SETTINGS.md`,
    `README.md` and the ten translated READMEs: "Inkling-2 yes, Inkling v1 no".
- [x] **CUDA tier comments.** `c/cu_xb.cu` and `c/cu_tier_ops.h` headers say the CUDA
  tier has no second device and no streaming; both exist (`cu_dev2_open_env`,
  `cu_stream_on`). Keep "no grouped step" (`cu_xb_step_begin` returns NULL) and the
  low-bit formats note.

Verify: `cd c && python3 -m unittest tests.test_family_registry tests.test_ui_docs tests.test_settings_doc_subcommands`

## 2. Metal in macOS setup

`coli setup` only ever passes `VK=1` or `CUDA=1` to make, so a Mac gets a CPU build.
Auto-select Metal for `qwen36` only: it is the one engine with a measured Metal decode
win (1.85 to 9.2 tok/s on an 8 GB M1,
`docs/experiments/qwen36-metal-graph-2026-10-05/`). The other Metal-capable engines
(glm, inkling, glm53, kimi) are reachable with `--backend metal`.

- [x] `c/setup_flow.py`
  - [x] `METAL_ENGINES`, `METAL_MEASURED` beside `VULKAN_IGPU_MEASURED`
  - [x] `"metal"` in `BACKEND_NAME` / `USING` / `CAN_BUILD`
  - [x] `toolchain()`: `can_build_metal` on darwin/arm64
  - [x] `choose_backend`: darwin branch, honours `exclude` so a failed build falls
    back to CPU
  - [x] `make_command`: `METAL=1`
  - [x] `binary_backends`: recognise a binary linked against `Metal.framework`
  - [x] `run_environment`: `COLI_METAL=1` for glm and glm53, plus `INK2_METAL=1` for
    inkling; `K3_METAL=1` alone for kimi (it reads no `COLI_METAL`); nothing for qwen36,
    whose Metal build runs the graph unless `COLI_METAL=0`
  - [x] resume filter accepts `"metal"`
  - [x] the reason line names the limits: no images or prompt logprobs under the graph,
    `COLI_METAL=0` restores them
- [x] `c/coli`: `--backend metal` choice; `cmd_build` passes `METAL=1` on darwin/arm64
  for `METAL_MEASURED` families
- [x] `docs/SETTINGS.md`
- [x] Tests in `c/tests/test_setup_flow.py` (backend choice, run configuration, make
  command, a `MetalEngineTable` modelled on `CudaEngineTable`)
- [x] Real run on this Mac, served as setup launches it (`coli serve --auto-tier`), 128 tokens, 3 runs after a warm-up: 5.75 to 5.90 s on Metal (about 22 tok/s) against 9.75 to 10.22 s with `COLI_METAL=0` (about 13 tok/s)

Done on this Mac: `coli setup --model qwen36-35b --backend auto --no-start --yes` chose
Metal, built `qwen36` with `METAL=1` and downloaded the model to
`~/colibri-models/qwen36-35b`.

Known and left alone: `c/model_fit.py` has no Metal speed figures, so setup's speed
estimate for a Mac is the CPU one. `c/setup_catalog.py` now labels it CPU instead of
Metal.

## 3. `POST /v1/embeddings` for qwen36

Pooled final hidden states of the chat model, not a trained embedding model. The hook
already exists: `g_hidden_sink` in `c/qwen36.c` exposes the final-normed hidden state,
and the Clef decision path (`q36_clef_decide`) shows a prefill-only step.

Semantics: mean pooling then L2 normalisation (`colibri.pooling: "mean" | "last"`);
`dimensions` only when equal to the hidden size; `encoding_format` float or base64;
input a string, a list of strings, a token array or a list of token arrays, at most 64;
raw text with no chat template.

- [x] Codec (`c/serve_codec.h`): `EMBED <id> <slot> <bytes> <pool> <ids>` request,
  `EMBEDDING <id> <dim> <bytes>` + little-endian f32 response, C test in
  `c/tests/test_serve_codec.c`
- [x] Engine (`c/qwen36.c`): reader code, both dispatchers, `q36_embed_serve_one`
  (reset the slot as a Clef decision does, encode, step, pool, write; the slot's
  conversation is not parked, it is read again at its next turn),
  `CAPS embed=<hidden>` only when the Metal graph is off
- [x] Engine test `c/tests/test_qwen36_embed_serve.py` + `make qwen36-embed-serve-check`,
  on the stdlib fixture `test_qwen36_graph.py` writes (the v128 fixtures need torch): repeat is byte-identical, norm about 1, text and its ids agree, a chat turn
  afterwards still works
- [x] Registry (`c/family_registry.py`): `embeddings` capability, true for qwen36
- [x] Gateway (`c/openai_server.py`): `Engine.embed()`, route, handler, 400
  `unsupported_endpoint` when the family or the running engine lacks it (the code the
  other routes use), `/v1/models` reporting
- [x] Gateway tests `c/tests/test_embeddings_api.py` with a fake engine
- [x] Golden fixtures: `c/tests/golden_fixture_capture.py` is a before/after tool
  against a running server with nothing committed, so no case is added to it. Run
  before and after the change on the real model: 9 of 10 cases byte-identical, and
  `/v1/models` differs only by the new `embeddings` capability and
  `embedding_dimensions`
- [x] Docs: `docs/api.md`, `docs/serve_protocol.md`,
  `docs/api-reference/openapi.json`, `README.md` + translations, `docs/qwen36.md`,
  `CHANGELOG.md`
- [x] Real run: same request twice gives identical vectors, also after a chat turn;
  paraphrases score 0.88 to 0.93, unrelated texts 0.58 to 0.64

Limit to remember: with item 2's Metal build, embeddings need `COLI_METAL=0`.

## 4. Performance experiment: Metal graph expert cache on 32 GB

Question: the graph's expert cache defaults to RAM/16 (2 GiB here, 1,213 of 10,240
experts) although all 18.1 GB of experts would fit in 32 GB. Every existing record is
from an 8 GB M1. Does a larger cache raise decode speed by at least 3% with identical
tokens?

**Result: no, it is a regression.** Record in
`docs/experiments/qwen36-graph-cache-32g-2026-11-28/`.

- [x] Weights downloaded by `coli setup`; `qwen36` built with `METAL=1`. Run on the
  model as setup leaves it, without `canonical.qc` / `experts.qc` (a change from the
  plan: it is what a new user has, and saves 19 GB).
- [x] 8 GiB against the default, 4 timed runs each: 12.94 against 18.81 tok/s
  (−31%), time to first token 3.9 s against 2.1 s, same text and same logits. Manifest
  validated by `c/experiment_manifest.py`, outcome `regression`.
- [x] 18 GiB: stopped after one run (13.26 tok/s, and swap in use rose from 1.77 GB
  to 7.38 GB). One sample, so no manifest; the log is kept.
- [x] Timer runs: the loss is outside the timed phases of `step()` (11.3 → 28.1 ms a
  token with four times the slots); the misses fall by two thirds and the fetch time
  by a tenth.

Open question it left: what in `step()` grows with the number of cache slots.
Answered in item 5.

## 5. Follow-ups (asked after the four items)

- [x] **What makes each step slower as the cache grows.** Two costs in the kernel's
  part of a GPU batch, about 156 batches a token: it grows with the Metal buffers the
  process holds (a slot was a buffer), and memory the GPU reads for the first time
  costs once. Found with call-stack samples and a temporary per-batch timer.
- [x] **Fix:** the cache's slots are cut from shared Metal heaps of 64 MiB
  (`q36_tensor_new_pooled` in `c/qwen36_metal.m`; `QWEN36_SLOT_HEAP=0` restores a
  buffer a slot). 1,024 tokens at 8 GiB: 19.7 to 25.1 tok/s (+27.5%), same tokens and
  logits; default cache unchanged (+0.2%). Record and manifests in
  `docs/experiments/qwen36-slot-heap-2026-11-28/`. The default cache size is not
  changed: the first-use cost remains, so short answers on a large cache still lose.
- [x] **Metal graph test:** `make test-qwen36-graph METAL=1` failed 2 of 34 before any
  change here (a run on a `ref.json` was counted as decoding `N_NEW=0` tokens). Fixed
  in `c/tests/test_qwen36_graph.py`; 34 of 34 pass.

## 6. The warm-up cost and the server case

- [x] **Warm-up cost: no engine fix, and a corrected explanation.** Writing the
  cache's memory at the start was tried and dropped without a commit: in the same
  machine state it is no faster (16.75 and 17.33 tok/s against 18.48 and 17.99; 18.66
  against 18.66). The slow start is the system finding memory when less is free than
  the cache takes (6 to 11% on 256 tokens); with the memory free there is none. The
  heap record's reading of it is corrected in place.
- [x] **Server case:** one `coli serve` a run, 36 different chat requests of 128
  tokens, 3 servers an arm: 27.88 against 21.32 tok/s with 8 GiB against the default
  (+30.7%), the same answers, ahead from the first request. Record and manifest in
  `docs/experiments/qwen36-server-cache-2026-11-28/`.

## 7. The default cache on 32 GB and up

- [x] Decided: raise it. `c/qwen36.c` takes a quarter of the RAM for the Metal graph's
  expert cache from 32 GB up (8 GiB on 32 GB, the measured size) and a sixteenth below,
  as before. `QWEN_EXPERT_CACHE_BYTES=2147483648` is the old size on a 32 GB Mac.
- [x] Checked: the engine reports 4,854 slots with nothing set; the 34 graph tests pass.
  The measurements are the 8 GiB arms of the two records above, the same configuration.

Known cost, stated in the changelog and the docs: 9 to 10 GB held against 4 to 5, and a
short answer in a new process can be 6 to 11% slower when less memory than that is
free. Not measured: 64 GB and up (a quarter there holds nearly every expert of this
model), 16 to 24 GB machines, other models.

What came next: [the audit of 2026-11-29](2026-11-29-audit.md).
