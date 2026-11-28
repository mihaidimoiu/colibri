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

- [ ] 0. Baseline: `make -C c check` passes on untouched `main`
- [x] 1. Stale docs and flags
- [ ] 2. Metal in macOS setup (code and tests done; real tok/s comparison open)
- [ ] 3. `POST /v1/embeddings` for qwen36 (code, tests and docs done; real-model run open)
- [ ] 4. Performance experiment: Metal graph expert cache on 32 GB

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
- [ ] Real run on this Mac: qwen36 tok/s with Metal and with `COLI_METAL=0`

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
- [ ] Golden fixtures: `c/tests/golden_fixture_capture.py` is a before/after tool
  against a running server with nothing committed, so no case is added to it; it is
  run before and after the change on the real model to show the other routes did not
  move
- [x] Docs: `docs/api.md`, `docs/serve_protocol.md`,
  `docs/api-reference/openapi.json`, `README.md` + translations, `docs/qwen36.md`,
  `CHANGELOG.md`
- [ ] Real run: same request twice gives identical vectors; a paraphrase pair scores
  higher than an unrelated pair

Limit to remember: with item 2's Metal build, embeddings need `COLI_METAL=0`.

## 4. Performance experiment: Metal graph expert cache on 32 GB

Question: the graph's expert cache defaults to RAM/16 (2 GiB here, 1,213 of 10,240
experts) although all 18.1 GB of experts would fit in 32 GB. Every existing record is
from an 8 GB M1. Does a larger cache raise decode speed by at least 3% with identical
tokens?

Single variable: `QWEN_EXPERT_CACHE_BYTES` (unset vs `18133549056`; a second manifest
at `8589934592`). No code change.

- [ ] Download the weights, build `qwen36` and `qwen36-canonical` with `METAL=1`,
  generate `canonical.qc` / `experts.qc`
- [ ] Gates: `test-qwen36-kernels`, `test-qwen36-graph METAL=1`, `make check`
- [ ] Runs: fixed `QWEN36_MTP=0`, `QWEN36_PROMPT_ROWS=1024`, `N_NEW=256`, one 2048-byte
  prompt, clean environment; warm the file cache before each run; one discarded
  warm-up; order B T T B B T T B; 60 s rest
- [ ] Record tok/s, TTFT, hit rate, peak footprint, swap before and after; one extra
  `COLI_TIMERS=1` run per arm kept out of the samples
- [ ] Correctness: generated text hash identical across runs, last logits equal between
  arms
- [ ] Write-up in `docs/experiments/qwen36-graph-cache-32g-<date>/` with raw logs and
  manifests validated by `c/experiment_manifest.py`, whatever the outcome

Claims are limited to a warm file cache (a cold one needs `sudo purge`). A run that
writes swap is kept in the log and excluded with the reason. If misses turn out not to
matter on this machine, the next candidate is loading missed experts in parallel in the
CPU engine (`moe_xf_run` in `c/qwen36.c`).
