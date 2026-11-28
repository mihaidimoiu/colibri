# Fork improvements: tracking plan (2026-11-28)

Four changes, done in order and committed straight to this fork's `main` (no pull
requests). Tick a box when the item is committed and pushed.

Test machine: Apple M1 Max, 10 cores, 32 GB, macOS. The only engine practical to run
here is `qwen36`.

## Ground rules

- Each item ends with `make -C c check` green before it is pushed.
- Zero compiler warnings (the upstream rule in `CONTRIBUTING.md`).
- This fork's `main` is 423 commits behind upstream `dev` (`JustVugg/colibri`), checked
  2026-11-28. The work is based on `main` as it stands; the four findings below were
  re-checked on upstream `dev` and are still open there.
- The Qwen3.6-35B weights are not on this machine yet. Real-model checks need about
  23 GB of download (`Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64`) plus about 19 GB of
  generated `canonical.qc` / `experts.qc`.

## Progress

- [ ] 0. Baseline: `make -C c check` passes on untouched `main`
- [ ] 1. Stale docs and flags
- [ ] 2. Metal in macOS setup
- [ ] 3. `POST /v1/embeddings` for qwen36
- [ ] 4. Performance experiment: Metal graph expert cache on 32 GB

## 1. Stale docs and flags

- [ ] **OLMoE CUDA.** `docs/gpu-parity.md` says "no CUDA path" (table row and bullet),
  but `c/Makefile` links the CUDA chain into `olmoe` and `docs/cuda.md` ("OLMoE on the
  card") measures it. Point the cell and the bullet at `cuda.md`; no number invented
  for this page's method.
- [ ] **Inkling tools.** Inkling v1 answers HTTP 400 to tools; Inkling-2 renders and
  parses them (`render_chat_inkling2`, `parse_inkling2_tool_calls` in
  `c/openai_server.py`).
  - [ ] `c/family_registry.py`: `tools=True` for the inkling family, with a comment that
    v1 checkpoints refuse. The flag is descriptive only (it feeds `public_metadata`).
  - [ ] `c/tests/test_family_registry.py`
    (`test_tools_capability_matches_what_the_renderer_actually_does`): a family
    supports tools when any of its renderers accepts them.
  - [ ] `docs/api.md` tool table and the HTTP 400 paragraph, `docs/SETTINGS.md`,
    `README.md` and the ten translated READMEs: "Inkling-2 yes, Inkling v1 no".
- [ ] **CUDA tier comments.** `c/cu_xb.cu` and `c/cu_tier_ops.h` headers say the CUDA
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

- [ ] `c/setup_flow.py`
  - [ ] `METAL_ENGINES`, `METAL_MEASURED` beside `VULKAN_IGPU_MEASURED`
  - [ ] `"metal"` in `BACKEND_NAME` / `USING` / `CAN_BUILD`
  - [ ] `toolchain()`: `can_build_metal` on darwin/arm64
  - [ ] `choose_backend`: darwin branch, honours `exclude` so a failed build falls
    back to CPU
  - [ ] `make_command`: `METAL=1`
  - [ ] `binary_backends`: recognise a binary linked against `Metal.framework`
  - [ ] `run_environment`: `COLI_METAL=1` (`K3_METAL=1` kimi, `INK2_METAL=1` inkling);
    nothing for qwen36, whose Metal build runs the graph unless `COLI_METAL=0`
  - [ ] resume filter accepts `"metal"`
  - [ ] the reason line names the limits: no images or logprobs under the graph,
    `KV_SLOTS>1` falls back to the CPU engine, `COLI_METAL=0` restores them
- [ ] `c/coli`: `--backend metal` choice; `cmd_build` passes `METAL=1` on darwin/arm64
  for `METAL_MEASURED` families
- [ ] `docs/SETTINGS.md`
- [ ] Tests in `c/tests/test_setup_flow.py` (backend choice, run configuration, make
  command, a `MetalEngineTable` modelled on `CudaEngineTable`)
- [ ] Real run on this Mac: qwen36 tok/s with Metal and with `COLI_METAL=0`

Known and left alone: `c/model_fit.py` has no Metal speed figures, so setup's speed
estimate for a Mac stays the CPU one.

## 3. `POST /v1/embeddings` for qwen36

Pooled final hidden states of the chat model, not a trained embedding model. The hook
already exists: `g_hidden_sink` in `c/qwen36.c` exposes the final-normed hidden state,
and the Clef decision path (`q36_clef_decide`) shows a prefill-only step.

Semantics: mean pooling then L2 normalisation (`colibri.pooling: "mean" | "last"`);
`dimensions` only when equal to the hidden size; `encoding_format` float or base64;
input a string, a list of strings, a token array or a list of token arrays, at most 64;
raw text with no chat template.

- [ ] Codec (`c/serve_codec.h`): `EMBED <id> <slot> <bytes> <pool> <ids>` request,
  `EMBEDDING <id> <dim> <bytes>` + little-endian f32 response, C test in
  `c/tests/test_serve_codec.c`
- [ ] Engine (`c/qwen36.c`): reader code, both dispatchers, `q36_embed_serve_one`
  (park the slot's conversation, reset, encode, step, pool, write),
  `CAPS embed=<hidden>` only when the Metal graph is off
- [ ] Engine harness `c/tests/qwen36_embed_serve_harness.py` + make target on the tiny
  fixture: repeat is byte-identical, norm about 1, text and its ids agree, a chat turn
  afterwards still works
- [ ] Registry (`c/family_registry.py`): `embeddings` capability, true for qwen36
- [ ] Gateway (`c/openai_server.py`): `Engine.embed()`, route, handler, 501 when the
  family or the running engine lacks it, `/v1/models` reporting
- [ ] Gateway tests `c/tests/test_embeddings_api.py` with a fake engine
- [ ] Golden fixtures in `c/tests/golden_fixture_capture.py`
- [ ] Docs: `docs/api.md`, `docs/serve_protocol.md`,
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
