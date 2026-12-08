"""qwen38 on a tiny Qwen4 GGUF this test writes: the CPU engine, and its Metal decode path against it.

Runs with `make -C c test-qwen38-metal` (it sets QWEN38_METAL_ENGINE; `METAL=1` builds the engine with
Metal); `make check` skips it. Standard library only.

The fixture (write_fixture) is a random but fixed (seed 1) qwen4exp GGUF in the shape of unsloth's
Qwen4-35B-A3B UD-Q4_K_XL file, made a model folder as the setup makes one (tools/gguf_link.py, which runs
tools/gguf_import.py in link mode): config.json, generation_config.json, gguf.json, tokenizer.json and
tokenizer_config.json next to model.gguf. Its geometry is within the shared Metal library's limits:

  8 layers, DeltaNet x3 then QSA (attention) x1, twice; hidden 256, four hyper-connection streams of rank 256;
  4 query heads on 2 KV heads of 128, rotary 32; an indexer of 4 heads of 64 with a budget of 32 positions
  in blocks of 4 (small, so a prompt can pass it); DeltaNet 2 key heads and 4 value heads of 128;
  32 routed experts of 256, 8 a token, a shared expert of 256; the n-gram embedding (PLE) at layer 1
  (ple.layers [1], 16 heads of 32); a byte-level vocabulary of 320 with the chat tokens; no MTP head (write_fixture's
  mtp variant adds one, blk.8, as the real file's blk.40).

Each tensor class has the real file's ggml type: the dense matrices Q8_0 (hyper-connections, DeltaNet,
attention, shared expert, the output hyper-connection), the routers, norms and DeltaNet vectors F32, the
indexer and the PLE projections BF16, the PLE convolution F16, token_embd and per_layer_token_embd IQ4_NL,
output Q6_K, and the routed experts as the real file varies them by depth: gate and up Q4_K in the first
five layers and Q5_K after, down Q5_K in the first three and Q6_K after. Like the real file (newer
llama.cpp converters), down and inject of a hyper-connection are one tensor (hc_*_down_inject), DeltaNet's
qkv and z one (attn_qkv_gate), its beta and alpha one (ssm_beta_alpha); norms are stored as 1 + w, A as
-exp(A_log).

Qwen38CpuTest needs only `make -C c qwen38`: the engine loads the folder with every tensor used
(GGUF_STRICT=1), generates greedily, the same tokens, text and logits bits twice, finite logits, in the
default and the exact settings, within, across and past the indexer budget; and the footing of the Metal
class's checks (the prompts' lengths, SHORT's decisive first tokens, the CPU's default-vs-exact gap).

Qwen38MetalTest runs when the engine was built with Metal and says `[qwen38-metal] graph ready`
(COLI_METAL=0 turns that path off; at exit it says `[qwen38-metal] forwards on the GPU: <n> (declined: <m>): <d>
decode steps, <v> verifies, <p> prompts (<r> rows in <s> segments)`). Its exact mode (QWEN36_METAL_EXACT=1) against
the CPU (COLI_METAL=0), both in the exact settings (EXACT): the same greedy tokens and text, the logits within 1e-4
of the largest |logit| (the Vulkan chain's gate, tests/vulkan_engines.sh chain_gate), every forward on the GPU,
the prompt's too; under the budget, across it while decoding and past it from the prompt on, where QSA's selection
runs on the GPU for every row past the budget, a prompt's each its own (the `QSA's selection on the GPU: <n> layer
rows (<p> of them prompts')` exit line). Past the budget Q38_METAL_QSA_CHECK=1 recomputes every selection on the
host with the CPU's code from the GPU's indexer rows: none may differ, nor a score's or a block key's bits (DROP_NEW
tokens after LONG: up to DROP_BLOCKS blocks of which a step keeps IDX_BUDGET / IDX_RATIO). ReLU's scores tie at 0
where every index head's product is negative; write_fixture(ties=True) makes the index queries the negated index
key (every head), so most blocks score 0 and the cut often falls among them: q38_block_desc's rule (equal scores,
the lower block) decides which, on the GPU as on the CPU. The KV rows are the host's own, wrapped by the GPU;
Q38_METAL_KV_WRAP=0 mirrors them in buffers of the GPU's own (the hand-over path). A prompt in segments
(Q38_METAL_PROMPT_ROWS=8), a prompt on the CPU then decode steps on the GPU (Q38_METAL_PROMPT=0) and a GPU prompt
then CPU steps (Q38_METAL_DECLINE_EVERY=1) are the hand-offs. Prompt lookup's verifies (COLI_LOOKUP_FORCE on a
ref.json of the CPU's own continuation: drafts accepted and rejected) run on the GPU with the tokens and the logits'
bits of plain decoding, and on the CPU with Q38_METAL_VERIFY=0. Its fast kernels (EXACT without
QWEN36_METAL_EXACT) against the same CPU run: the first FAST_FIRST_TOKENS tokens equal and the logits up to the
first different token within FAST_TOL; the default settings within DEFAULT_TOL (see there). The routed experts run
on the GPU at every layer of its forwards (the `routed experts of <n> layers on the GPU` exit line), exact with a
cache of SMALL_CACHE slots a layer too (misses read and slots evicted during the GPU's forwards; a prompt's
experts in groups of half the cache), with CPU steps between, and with Q38_METAL_EXPERTS=0 (phase 1: the routed
experts on the CPU). Prompt lookup is off in every run (COLI_LOOKUP=0) but the verifies' own.

Ahead of the routers (phase 5, Q38_METAL_AHEAD): the GPU routes (q38_route, the CPU's choices and gates bit for bit)
and the experts find their slots in a table, a choice not cached stopping what follows it (the gate). Against the
same run that waits at every layer (Q38_METAL_AHEAD=0), the logits' bits: every expert cached (a step one batch, exact
and fast), windows stopped in their middle by misses (Q38_METAL_AHEAD_WINDOW, the cache's hits and misses exactly the
waiting run's), a small cache layer by layer with the guessed experts read ahead (Q38_METAL_AHEAD=1: every choice
counted once, QSA's selections the CPU's), verifies (lookup's forced drafts, plain decoding's bits); a prompt routed
on the GPU against the CPU routing it (Q38_METAL_ROUTE_ROWS=0). No kernel without the gate may be encoded ahead.

Layer by layer (phase 6, Q38_METAL_LAYER_ROWS): a prompt of several segments runs each layer over a chunk's segments
before the next layer, the layer's experts found once a chunk; exact, the bits of the same prompt segment by segment.
The MTP head on the GPU (phase 6, q38m_mtp_rows; the mtp fixture, Q38_MTP=1): exact, its draft logits (Q38_MTP_DUMP)
within 1e-5 of the CPU head's; its forced drafts (Q38_MTP_FORCE) give plain decoding's tokens and logits' bits on the
GPU; Q38_METAL_MTP=0 leaves its passes to the CPU.
"""
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

ENGINE = os.environ.get("QWEN38_METAL_ENGINE")
C_DIR = Path(__file__).resolve().parent.parent
LINK_TOOL = C_DIR / "tools" / "gguf_link.py"

# ---------------------------------------------------------------- the fixture's geometry
LAYERS, INTERVAL = 8, 4                     # attention (QSA) at layers 3 and 7
HIDDEN, HC, HC_RANK = 256, 4, 256
WIDTH = HC * HIDDEN                         # the hyper-connections' four streams
Q_HEADS, KV_HEADS, HEAD_DIM, ROPE_DIM = 4, 2, 128, 32
IDX_HEADS, IDX_DIM, IDX_BUDGET, IDX_RATIO = 4, 64, 32, 4
EXPERTS, TOPK, INTER, SHARED = 32, 8, 256, 256
DN_KHEADS, DN_VHEADS, DN_KDIM, DN_VDIM, DN_CONVK = 2, 4, 128, 128, 4
DN_CONV = 2 * DN_KHEADS * DN_KDIM + DN_VHEADS * DN_VDIM
PLE_LAYER, NGRAM, PER_NGRAM, PLE_ROW, PLE_CONVK = 1, 3, 8, 32, 4
PLE_HEADS = (NGRAM - 1) * PER_NGRAM
PLE_DIM = PLE_ROW * PLE_HEADS
# the hash constants: the real file's multipliers, small prime vocabularies per head
PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
PLE_VOCABS = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173]
PLE_OFFSETS = [sum(PLE_VOCABS[:h]) for h in range(PLE_HEADS)]
ATTN = [i for i in range(LAYERS) if (i + 1) % INTERVAL == 0]

# ---------------------------------------------------------------- the tokenizer: byte-level BPE
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
BIGRAMS = ("th he in er an re on at en nd ti es or te of ed is it al ar st to nt ng se ha as ou io le ve co me de "
           "hi").split()


def byte_symbols():
    """GPT-2's bytes_to_unicode: the printable symbol of each byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = dict(zip(bs, cs))
    return [chr(table[b]) for b in range(256)]


def vocabulary():
    """(tokens, token types, merges): the 256 bytes, a space before each letter and some bigrams, then the chat
    tokens (type 3, control)."""
    pieces = byte_symbols()
    merges = ["Ġ " + chr(c) for c in range(ord("a"), ord("z") + 1)] + [f"{a} {b}" for a, b in BIGRAMS]
    tokens = pieces + [m.replace(" ", "") for m in merges] + SPECIALS
    assert len(set(tokens)) == len(tokens)
    return tokens, [1] * (len(tokens) - len(SPECIALS)) + [3] * len(SPECIALS), merges


TOKENS, TOKEN_TYPES, MERGES = vocabulary()
VOCAB = len(TOKENS)                         # 320
EOT, IM_START, IM_END = (TOKENS.index(s) for s in SPECIALS)

# ---------------------------------------------------------------- GGUF
U32, I32, F32_KV, BOOL, STR, ARR, U64, I64 = 4, 5, 6, 7, 8, 9, 10, 11
# a ggml type's id, weights and bytes per block, and the deviation of its weights for a block scale of 1 with
# random codes and sub-block scales (tests/test_qwen36_graph.py's GGML)
GGML = {"F32": (0, 1, 4, 1.0), "F16": (1, 1, 2, 1.0), "Q8_0": (8, 32, 34, 73.9), "Q4_K": (12, 256, 144, 258.3),
        "Q5_K": (13, 256, 176, 526.9), "Q6_K": (14, 256, 210, 1365.7), "IQ4_NL": (20, 32, 18, 67.2),
        "BF16": (30, 1, 2, 1.0)}


def gguf_value(kind, value):
    if kind == ARR:
        atype, items = value
        return struct.pack("<IQ", atype, len(items)) + b"".join(gguf_value(atype, v) for v in items)
    if kind == STR:
        data = value.encode()
        return struct.pack("<Q", len(data)) + data
    return struct.pack({U32: "<I", I32: "<i", F32_KV: "<f", BOOL: "<?", U64: "<Q", I64: "<q"}[kind], value)


def write_gguf(path, metadata, tensors):
    """GGUF v3: metadata (key, type, value; an array's value is (item type, items)), tensors (name, dimensions
    from the row's, ggml type name, bytes), the data aligned to 32 bytes."""
    out, offset = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(metadata))], 0
    for key, kind, value in metadata:
        out.append(gguf_value(STR, key) + struct.pack("<I", kind) + gguf_value(kind, value))
    for name, ne, kind, data in tensors:
        _, per, size, _ = GGML[kind]
        n = math.prod(ne)
        assert ne[0] % per == 0 and len(data) == n // per * size, (name, ne, kind, len(data))
        out.append(gguf_value(STR, name) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, GGML[kind][0], offset))
        offset += -(-len(data) // 32) * 32
    head = b"".join(out)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        for *_, data in tensors:
            f.write(data + b"\0" * (-len(data) % 32))


def blocks(rng, kind, n, sd):
    """n weights of a block type as random codes, with block scales that give them about this deviation."""
    _, per, size, unit = GGML[kind]
    data = bytearray(rng.randbytes(n // per * size))
    for o in range(0, len(data), size):
        d = sd / unit * (0.5 + rng.random())
        if kind in ("Q4_K", "Q5_K"):
            data[o:o + 4] = struct.pack("<ee", d, d * (7.5 if kind == "Q4_K" else 15.5))
        elif kind == "Q6_K":
            data[o + 208:o + 210] = struct.pack("<e", d)
        else:
            data[o:o + 2] = struct.pack("<e", d)
    return bytes(data)


def expert_types(layer):
    """(gate and up, down) of a layer's routed experts, as the real file varies them by depth (Q4_K for the first
    60% of the layers and Q5_K after; Q5_K for the first 40% and Q6_K after)."""
    return ("Q4_K" if layer < LAYERS * 6 // 10 else "Q5_K"), ("Q5_K" if layer < LAYERS * 4 // 10 else "Q6_K")


def write_fixture(folder, ties=False, mtp=False):
    """model.gguf in folder, then the model folder around it as tools/gguf_link.py makes one. ties: the indexer's
    query rows the negated key rows (each head), the rest as without (the same random draws). mtp: an MTP head
    too, blk.<LAYERS> as the real file has it (an attention layer with QSA and the MoE, nextn.eh_proj, its norms
    and its mixer, every matrix Q5_K), drawn after the model's tensors (the model's the same draws)."""
    rng = random.Random(1)
    tensors = []

    def floats(n, scale, center=0.0):
        return [center + (rng.random() * 2 - 1) * 3 ** 0.5 * scale for _ in range(n)]

    def raw(name, ne, kind, values):
        if kind == "F32":
            data = array("f", values).tobytes()
        elif kind == "F16":
            data = struct.pack(f"<{len(values)}e", *values)
        else:   # BF16, rounded to nearest even
            bits = array("I", array("f", values).tobytes())
            data = array("H", [(u + 0x7FFF + ((u >> 16) & 1)) >> 16 for u in bits]).tobytes()
        tensors.append((name, ne, kind, data))

    def matrix(name, ne, sd, kind="Q8_0"):
        if kind in ("F32", "F16", "BF16"):
            raw(name, ne, kind, floats(math.prod(ne), sd))
        else:
            tensors.append((name, ne, kind, blocks(rng, kind, math.prod(ne), sd)))

    def norm(name, n):   # stored as 1 + w
        raw(name, [n], "F32", floats(n, 0.1, 1.0))

    matrix("token_embd.weight", [HIDDEN, VOCAB], 1.0, "IQ4_NL")
    matrix("output.weight", [HIDDEN, VOCAB], 0.25, "Q6_K")
    norm("output_hc_norm.weight", WIDTH)
    matrix("output_hc_down.weight", [WIDTH, HC_RANK], WIDTH ** -0.5)
    matrix("output_hc_up.weight", [HC_RANK, WIDTH], HC_RANK ** -0.5)
    matrix("per_layer_token_embd.weight", [PLE_ROW, sum(PLE_VOCABS)], 1.0, "IQ4_NL")
    for i in range(LAYERS):
        p = f"blk.{i}."
        for hc in ("attn", "ffn"):   # down (rank rows) and inject (a row per stream), one tensor
            norm(p + f"hc_{hc}_norm.weight", WIDTH)
            matrix(p + f"hc_{hc}_down_inject.weight", [WIDTH, HC_RANK + HC], WIDTH ** -0.5)
            matrix(p + f"hc_{hc}_up.weight", [HC_RANK, WIDTH], HC_RANK ** -0.5)
        if i in ATTN:
            norm(p + "attn_q_norm.weight", HEAD_DIM)
            norm(p + "attn_k_norm.weight", HEAD_DIM)
            matrix(p + "attn_q.weight", [HIDDEN, Q_HEADS * HEAD_DIM * 2], HIDDEN ** -0.5)   # query and gate
            matrix(p + "attn_k.weight", [HIDDEN, KV_HEADS * HEAD_DIM], HIDDEN ** -0.5)
            matrix(p + "attn_v.weight", [HIDDEN, KV_HEADS * HEAD_DIM], HIDDEN ** -0.5)
            matrix(p + "attn_output.weight", [Q_HEADS * HEAD_DIM, HIDDEN], (Q_HEADS * HEAD_DIM) ** -0.5)
            matrix(p + "indexer.q_proj.weight", [HIDDEN, IDX_HEADS * IDX_DIM], HIDDEN ** -0.5, "BF16")
            matrix(p + "indexer.k_proj.weight", [HIDDEN, IDX_DIM], HIDDEN ** -0.5, "BF16")
            norm(p + "indexer.q_norm.weight", IDX_DIM)
            norm(p + "indexer.k_norm.weight", IDX_DIM)
        else:
            matrix(p + "attn_qkv_gate.weight", [HIDDEN, DN_CONV + DN_VHEADS * DN_VDIM], HIDDEN ** -0.5)
            matrix(p + "ssm_beta_alpha.weight", [HIDDEN, 2 * DN_VHEADS], HIDDEN ** -0.5)
            raw(p + "ssm_a", [DN_VHEADS], "F32", [-math.exp(0.5 + 1.5 * rng.random()) for _ in range(DN_VHEADS)])
            raw(p + "ssm_conv1d.weight", [DN_CONVK, DN_CONV], "F32", floats(DN_CONVK * DN_CONV, 0.5))
            raw(p + "ssm_dt.bias", [DN_VHEADS], "F32", [rng.random() - 0.5 for _ in range(DN_VHEADS)])
            raw(p + "ssm_norm.weight", [DN_VDIM], "F32", floats(DN_VDIM, 0.1, 1.0))   # the one norm kept as w
            matrix(p + "ssm_out.weight", [DN_VHEADS * DN_VDIM, HIDDEN], (DN_VHEADS * DN_VDIM) ** -0.5)
        if i == PLE_LAYER:
            matrix(p + "ple_key.weight", [PLE_DIM, WIDTH], PLE_DIM ** -0.5, "BF16")
            matrix(p + "ple_value.weight", [PLE_DIM, HIDDEN], PLE_DIM ** -0.5, "BF16")
            matrix(p + "ple_conv1d.weight", [PLE_CONVK, WIDTH], 0.5, "F16")
            for part in ("conv", "key", "query"):
                norm(p + f"ple_norm_{part}.weight", WIDTH)
        matrix(p + "ffn_gate_inp.weight", [HIDDEN, EXPERTS], 3 * HIDDEN ** -0.5, "F32")
        raw(p + "ffn_gate_inp_shexp.weight", [HIDDEN], "F32", floats(HIDDEN, HIDDEN ** -0.5))
        matrix(p + "ffn_gate_shexp.weight", [HIDDEN, SHARED], HIDDEN ** -0.5)
        matrix(p + "ffn_up_shexp.weight", [HIDDEN, SHARED], HIDDEN ** -0.5)
        matrix(p + "ffn_down_shexp.weight", [SHARED, HIDDEN], SHARED ** -0.5)
        gate_up, down = expert_types(i)
        matrix(p + "ffn_gate_exps.weight", [HIDDEN, INTER, EXPERTS], HIDDEN ** -0.5, gate_up)
        matrix(p + "ffn_up_exps.weight", [HIDDEN, INTER, EXPERTS], HIDDEN ** -0.5, gate_up)
        matrix(p + "ffn_down_exps.weight", [INTER, HIDDEN, EXPERTS], INTER ** -0.5, down)
    if mtp:   # the head: blk.<LAYERS>, its matrices Q5_K as the real file's
        p, q5 = f"blk.{LAYERS}.", "Q5_K"
        for hc in ("attn", "ffn"):
            norm(p + f"hc_{hc}_norm.weight", WIDTH)
            matrix(p + f"hc_{hc}_down_inject.weight", [WIDTH, HC_RANK + HC], WIDTH ** -0.5, q5)
            matrix(p + f"hc_{hc}_up.weight", [HC_RANK, WIDTH], HC_RANK ** -0.5, q5)
        norm(p + "attn_q_norm.weight", HEAD_DIM)
        norm(p + "attn_k_norm.weight", HEAD_DIM)
        matrix(p + "attn_q.weight", [HIDDEN, Q_HEADS * HEAD_DIM * 2], HIDDEN ** -0.5, q5)
        matrix(p + "attn_k.weight", [HIDDEN, KV_HEADS * HEAD_DIM], HIDDEN ** -0.5, q5)
        matrix(p + "attn_v.weight", [HIDDEN, KV_HEADS * HEAD_DIM], HIDDEN ** -0.5, q5)
        matrix(p + "attn_output.weight", [Q_HEADS * HEAD_DIM, HIDDEN], (Q_HEADS * HEAD_DIM) ** -0.5, q5)
        matrix(p + "indexer.q_proj.weight", [HIDDEN, IDX_HEADS * IDX_DIM], HIDDEN ** -0.5, "BF16")
        matrix(p + "indexer.k_proj.weight", [HIDDEN, IDX_DIM], HIDDEN ** -0.5, "BF16")
        norm(p + "indexer.q_norm.weight", IDX_DIM)
        norm(p + "indexer.k_norm.weight", IDX_DIM)
        matrix(p + "ffn_gate_inp.weight", [HIDDEN, EXPERTS], 3 * HIDDEN ** -0.5, "F32")
        raw(p + "ffn_gate_inp_shexp.weight", [HIDDEN], "F32", floats(HIDDEN, HIDDEN ** -0.5))
        matrix(p + "ffn_gate_shexp.weight", [HIDDEN, SHARED], HIDDEN ** -0.5, q5)
        matrix(p + "ffn_up_shexp.weight", [HIDDEN, SHARED], HIDDEN ** -0.5, q5)
        matrix(p + "ffn_down_shexp.weight", [SHARED, HIDDEN], SHARED ** -0.5, q5)
        matrix(p + "ffn_gate_exps.weight", [HIDDEN, INTER, EXPERTS], HIDDEN ** -0.5, q5)
        matrix(p + "ffn_up_exps.weight", [HIDDEN, INTER, EXPERTS], HIDDEN ** -0.5, q5)
        matrix(p + "ffn_down_exps.weight", [INTER, HIDDEN, EXPERTS], INTER ** -0.5, q5)
        matrix(p + "nextn.eh_proj.weight", [2 * HIDDEN, HIDDEN], (2 * HIDDEN) ** -0.5, q5)   # [embedding | hidden]
        norm(p + "nextn.enorm.weight", HIDDEN)
        norm(p + "nextn.hnorm.weight", WIDTH)
        norm(p + "nextn.hc_head_norm.weight", WIDTH)
        matrix(p + "nextn.hc_head_down.weight", [WIDTH, HC_RANK], WIDTH ** -0.5, q5)
        matrix(p + "nextn.hc_head_up.weight", [HC_RANK, WIDTH], HC_RANK ** -0.5, q5)
    a = "qwen4exp."
    recurrent = [i not in ATTN for i in range(LAYERS)] + [False] * mtp
    metadata = [
        ("general.architecture", STR, "qwen4exp"), ("general.type", STR, "model"),
        ("general.name", STR, "Qwen4-Tiny-Test"), ("general.size_label", STR, f"{EXPERTS}x0.01B"),
        (a + "block_count", U32, LAYERS + mtp), (a + "context_length", U32, 1048576),
        (a + "embedding_length", U32, HIDDEN), (a + "attention.head_count", U32, Q_HEADS),
        (a + "attention.head_count_kv", U32, KV_HEADS), (a + "rope.dimension_sections", ARR, (I32, [6, 5, 5, 0])),
        (a + "rope.freq_base", F32_KV, 10000000.0), (a + "attention.layer_norm_rms_epsilon", F32_KV, 1e-6),
        (a + "expert_count", U32, EXPERTS), (a + "expert_used_count", U32, TOPK),
        (a + "attention.key_length", U32, HEAD_DIM), (a + "attention.value_length", U32, HEAD_DIM),
        (a + "expert_feed_forward_length", U32, INTER), (a + "expert_shared_feed_forward_length", U32, SHARED),
        (a + "nextn_predict_layers", U32, int(mtp)),
        (a + "ssm.conv_kernel", U32, DN_CONVK), (a + "ssm.state_size", U32, DN_KDIM),
        (a + "ssm.group_count", U32, DN_KHEADS), (a + "ssm.time_step_rank", U32, DN_VHEADS),
        (a + "ssm.inner_size", U32, DN_VHEADS * DN_VDIM),
        (a + "attention.recurrent_layers", ARR, (BOOL, recurrent)), (a + "full_attention_interval", U32, INTERVAL),
        (a + "rope.dimension_count", U32, ROPE_DIM),
        (a + "hyper_connection.count", U32, HC), (a + "hyper_connection.low_rank", U32, HC_RANK),
        (a + "attention.indexer.head_count", U32, IDX_HEADS), (a + "attention.indexer.key_length", U32, IDX_DIM),
        (a + "attention.indexer.top_k", U32, IDX_BUDGET),
        (a + "attention.compress_ratios", ARR, (I32, [0 if r else IDX_RATIO for r in recurrent])),
        (a + "ple.layers", ARR, (I32, [PLE_LAYER])), (a + "ple.ngram_size", U32, NGRAM),
        (a + "ple.heads_per_ngram", U32, PER_NGRAM), (a + "ple.conv_kernel", U32, PLE_CONVK),
        (a + "ple.eos_token_id", U32, EOT), (a + "ple.image_token_id", U32, IM_START),
        (a + "embedding_length_per_layer_input", U32, PLE_ROW),
        (a + "ple.layer_multipliers", ARR, (I64, PLE_MULTIPLIERS)),
        (a + "ple.head_offsets", ARR, (I64, PLE_OFFSETS)), (a + "ple.head_vocab_sizes", ARR, (I64, PLE_VOCABS)),
        ("tokenizer.ggml.model", STR, "gpt2"), ("tokenizer.ggml.pre", STR, "qwen4"),
        ("tokenizer.ggml.tokens", ARR, (STR, TOKENS)), ("tokenizer.ggml.token_type", ARR, (I32, TOKEN_TYPES)),
        ("tokenizer.ggml.merges", ARR, (STR, MERGES)),
        ("tokenizer.ggml.eos_token_id", U32, IM_END), ("tokenizer.ggml.padding_token_id", U32, EOT),
        ("tokenizer.ggml.add_bos_token", BOOL, False), ("tokenizer.ggml.add_eos_token", BOOL, False),
        ("general.quantization_version", U32, 2),
    ]
    if ties:   # BF16: the sign bit is the high byte's top bit
        keys = {name: data for name, _, _, data in tensors if name.endswith("indexer.k_proj.weight")}
        for j, (name, ne, kind, data) in enumerate(tensors):
            if name.endswith("indexer.q_proj.weight"):
                k = keys[name.replace("q_proj", "k_proj")]
                neg = bytes(b ^ 0x80 if i % 2 else b for i, b in enumerate(k))
                tensors[j] = (name, ne, kind, neg * IDX_HEADS)
    write_gguf(os.path.join(folder, "model.gguf"), metadata, tensors)
    p = subprocess.run([sys.executable, str(LINK_TOOL), folder], capture_output=True, text=True, timeout=300)
    if p.returncode:
        raise AssertionError(f"gguf_link.py failed:\n{p.stdout}\n{p.stderr}")


# ---------------------------------------------------------------- runs
# The exact settings: the matrices' blocks with the reference dot products, the KV cache and the BF16 weights
# in f32, the trunk's rows unquantized (the oracle's settings, tests/qwen4_moe_oracle.py)
EXACT = {"GQ_EXACT": "1", "Q38_KV": "f32", "Q38_NATIVE_BF16": "0", "Q38_TRUNK_CPU_INT8": "0"}
CPU = {"COLI_METAL": "0"}
GPU_EXACT = {"QWEN36_METAL_EXACT": "1"}
# Prompts, their token counts checked (Qwen38CpuTest.test_prompt_lengths): SHORT (18 tokens) decodes N_SHORT
# tokens within the indexer's budget (every block kept, QSA is causal attention), CROSS (26) passes it while
# decoding, LONG (57) from the prompt on. A position sees every block while its visible rows are fewer than
# IDX_BUDGET + IDX_RATIO (36). SHORT's first tokens are decisive (test_short_prompt_is_decisive), so the fast
# mode's token check does not hang on a near tie.
SHORT, N_SHORT = "Colibri flies at dawn.", 8
CROSS, N_CROSS = "The hummingbird sat on the red flower.", 16
LONG, N_LONG = "Once upon a time, a small bird flew over the hills and the rivers, singing to the trees.", 8
# LONG then DROP_NEW tokens: the last step sees DROP_BLOCKS complete blocks and keeps IDX_BUDGET / IDX_RATIO (8)
DROP_NEW = 40
DROP_BLOCKS = (57 + DROP_NEW - 1) // IDX_RATIO
STEPS = re.compile(r"\[qwen38-metal\] forwards on the GPU: (\d+) \(declined: (\d+)\): (\d+) decode steps, (\d+) verifies, "
                   r"(\d+) prompts \((\d+) rows in (\d+) segments\)")
PROMPT_TOKENS = re.compile(r"\[enc\] prompt tokens: (\d+)")
MOE = re.compile(r"\[qwen38-metal\] routed experts of (\d+) layers on the GPU, (\d+) on the CPU")
QSA = re.compile(r"\[qwen38-metal\] QSA's selection on the GPU: (\d+) layer rows \((\d+) of them prompts'\)")
CHECK = re.compile(r"\[qwen38-metal\] QSA check: (\d+) selections, (\d+) differ from the CPU's, (\d+) cut through "
                   r"equal scores; scores: (\d+) of (\d+) differ in bits; block keys: (\d+) of (\d+); index queries: "
                   r"(\d+) layers differ")
KV_ROWS = re.compile(r"\[qwen38-metal\] KV rows on the GPU: ([\d.]+) MiB the host's own \(wrapped\), ([\d.]+) MiB "
                     r"mirrored")
CHECK_ON = {"Q38_METAL_QSA_CHECK": "1"}
AHEAD = re.compile(r"\[qwen38-metal\] ahead of their routers: (\d+) forwards \((\d+) pipelined\) in (\d+) windows, (\d+) "
                   r"layers ran ahead, (\d+) stopped at an expert not cached")
READ_AHEAD = re.compile(r"\[qwen38-metal\] read ahead: (\d+) experts \((\d+) of them routed to")
HITS = re.compile(r"Expert cache hit rate: [\d.]+% \(hit=(\d+) miss=(\d+)\)")
WAIT = {"Q38_METAL_AHEAD": "0"}   # every layer waits for the CPU's routing (phase 4)
PIPE = {"Q38_METAL_AHEAD": "1"}   # with a cache short of a layer's experts: layer by layer, the guesses read ahead
LOOKUP = re.compile(r"\[qwen38 lookup\] run: [^\n]*\((\d+)/(\d+) drafts in (\d+) verifies\)")
MTP_RUN = re.compile(r"\[qwen38 MTP\] run: [^\n]*acceptance [\d.]+% \((\d+)/(\d+) drafts\)")
MTP_GPU = re.compile(r"\[qwen38-metal\] MTP head on the GPU: (\d+) passes \((\d+) rows, (\d+) drafts\)[^\n]*; (\d+) passes "
                     r"the CPU's")
MTP_ON = {"Q38_MTP": "1", "Q38_MTP_DUMP": "auto", "COLI_SPEC_GATE": "0"}   # the head drafts, its records kept
MTP_OFF = {"Q38_MTP": "0"}
SEGMENTS = {"Q38_METAL_PROMPT_ROWS": "8"}   # LONG's 57 prompt rows in 8 segments
BY_SEGMENT = {"Q38_METAL_LAYER_ROWS": "0"}   # a prompt segment by segment (every layer on a segment, then the next)
LAYER_MAJOR = re.compile(r"\[qwen38-metal\] prompts layer by layer: (\d+) chunks of up to \d+ rows in (\d+) segments "
                         r"\((\d+) with the host's streams in place\)")
# a cache of SMALL_CACHE experts a layer, of EXPERTS: a decode step reads experts from the file into slots the
# GPU reads, and evicts others
SMALL_CACHE = 10

_fixture = {}


def fixture(ties=False, mtp=False):
    """The model folder (ties: write_fixture's ties variant; mtp: with an MTP head), written once for the module."""
    if "snap" not in _fixture:
        d = tempfile.mkdtemp(prefix="qwen38-metal-")
        unittest.addModuleCleanup(shutil.rmtree, d, True)
        snap = os.path.join(d, "snap")
        os.mkdir(snap)
        write_fixture(snap)
        _fixture.update(dir=d, snap=snap, runs=0)
    if ties and "ties" not in _fixture:
        snap = os.path.join(_fixture["dir"], "ties")
        os.mkdir(snap)
        write_fixture(snap, ties=True)
        _fixture["ties"] = snap
    if mtp and "mtp" not in _fixture:
        snap = os.path.join(_fixture["dir"], "mtp")
        os.mkdir(snap)
        write_fixture(snap, mtp=True)
        _fixture["mtp"] = snap
    return _fixture["ties" if ties else "mtp" if mtp else "snap"]


def floats_of(path):
    data = array("f")
    with open(path, "rb") as f:
        data.frombytes(f.read())
    return data


def run_engine(prompt, n_new, *envs, cap=None, ties=False, ref=None, mtp=False):
    """A run on the prompt's text: its exit code, text (stdout), stderr, logits rows (DUMP) and their argmax
    (the greedy tokens), the prompt's token count, the GPU's decode steps (None without the line) and the
    layers whose routed experts ran on the GPU and on the CPU (None without the line), the layer steps of QSA's
    selection on the GPU (0 without the line), Q38_METAL_QSA_CHECK's counts (None without the line) and the KV rows'
    MiB wrapped and mirrored (None without the line). cap: the expert cache's slots a layer (every expert by
    default); ties: write_fixture's ties variant; ref: (prompt ids, full ids), the run a ref.json's (the engine then
    prints the ids it chose, `C engine : ...`, its exit code 1 where they are not the full ids'). Prompt lookup is off
    (COLI_LOOKUP=0) unless an env turns it on. gpu_steps: (forwards on the GPU, declined); gpu_forwards: (decode
    steps, verifies, prompts, prompt rows, segments); qsa_prompt: the prompts' rows of qsa_layers."""
    snap = fixture(ties, mtp)
    _fixture["runs"] += 1
    out = os.path.join(_fixture["dir"], f"run{_fixture['runs']}")
    os.mkdir(out)
    path = os.path.join(out, "prompt.txt")
    with open(path, "w") as f:
        f.write(prompt)
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "SNAP": snap, "N_NEW": str(n_new),
           "DUMP": os.path.join(out, "logits.f32"), "OMP_NUM_THREADS": "2", "Q38_MAXT": "256",
           "USAGE_SAVE": "0", "COLI_USAGE": os.path.join(out, "usage"), "COLI_LOOKUP": "0"}
    for e in envs:
        env.update(e)
    env = {k: v for k, v in env.items() if v is not None}   # None takes a variable out
    if env.get("Q38_MTP_DUMP") == "auto":   # the MTP head's draft records (mtp_records)
        env["Q38_MTP_DUMP"] = os.path.join(out, "mtp.bin")
    if ref is not None:   # a ref.json: the prompt's ids and the ids to follow (prompt lookup's forced drafts)
        path = os.path.join(out, "ref.json")
        with open(path, "w") as f:
            json.dump({"schema_version": 1, "prompt_ids": ref[0], "full_ids": ref[1]}, f)
    p = subprocess.run([ENGINE, str(cap or EXPERTS), "8", path], env=env, capture_output=True, timeout=600)
    err = p.stderr.decode(errors="replace")
    logits = floats_of(env["DUMP"]) if os.path.exists(env["DUMP"]) else array("f")
    rows = [logits[r * VOCAB:(r + 1) * VOCAB] for r in range(len(logits) // VOCAB)]
    tokens = [max(range(VOCAB), key=lambda i, row=row: (row[i], -i)) for row in rows]   # the first largest
    m = PROMPT_TOKENS.search(err)
    steps, moe, qsa, check, kv = STEPS.findall(err), MOE.findall(err), QSA.findall(err), CHECK.findall(err), \
        KV_ROWS.findall(err)
    chosen = re.search(rb"C engine : ([0-9 ]+)", p.stdout)
    lookup = LOOKUP.findall(err)
    ahead, read_ahead, hits = AHEAD.findall(err), READ_AHEAD.findall(err), HITS.findall(err)
    mtp, mtp_gpu = MTP_RUN.findall(err), MTP_GPU.findall(err)
    records = []
    if env.get("Q38_MTP_DUMP") and os.path.exists(env["Q38_MTP_DUMP"]):
        with open(env["Q38_MTP_DUMP"], "rb") as f:
            data = f.read()
        size = 8 + 4 * VOCAB
        for i in range(len(data) // size):
            row, token = struct.unpack_from("<ii", data, i * size)
            records.append((row, token, array("f", data[i * size + 8:(i + 1) * size])))
    return {"code": p.returncode, "text": p.stdout, "stderr": err, "rows": rows,
            "ids": [int(t) for t in chosen.group(1).split()] if chosen else None,
            "gpu_forwards": tuple(map(int, steps[-1][2:])) if steps else None,
            "qsa_prompt": int(qsa[-1][1]) if qsa else 0,
            "lookup": tuple(map(int, lookup[-1])) if lookup else None,
            "tokens": tokens, "n_new": n_new, "prompt_tokens": int(m.group(1)) if m else None,
            "gpu_steps": tuple(map(int, steps[-1][:2])) if steps else None,
            "moe_layers": tuple(map(int, moe[-1])) if moe else None,
            "qsa_layers": int(qsa[-1][0]) if qsa else 0,
            "check": tuple(map(int, check[-1])) if check else None,
            "kv_mib": tuple(map(float, kv[-1])) if kv else None,
            "ahead": tuple(map(int, ahead[-1])) if ahead else None,
            "read_ahead": tuple(map(int, read_ahead[-1])) if read_ahead else None,
            "hits": tuple(map(int, hits[-1])) if hits else None,
            "mtp": tuple(map(int, mtp[-1])) if mtp else None,
            "mtp_gpu": tuple(map(int, mtp_gpu[-1])) if mtp_gpu else None, "mtp_records": records}


def qsa_rows(first, last):
    """The positions first .. last whose row selects blocks (more than IDX_BUDGET / IDX_RATIO complete blocks)."""
    return sum((p + 1) // IDX_RATIO > IDX_BUDGET // IDX_RATIO for p in range(first, last + 1))


def byte_ids(text):
    """The fixture's token ids of text, a byte a token (the vocabulary's first 256 pieces are the bytes)."""
    return list(text.encode())


def max_gap(a, b):
    """The largest |difference| of two lists of rows, and the largest |value| of the first."""
    gap = max((abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)), default=float("inf"))
    return gap, max((abs(x) for r in a for x in r), default=0.0)


def common_rows(a, b):
    """The rows of two runs that follow the same tokens: up to the first different token, its row included."""
    same = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), len(a["tokens"]))
    return min(same + 1, len(a["rows"]), len(b["rows"]))


def margins(run):
    """Each row's gap between its largest and second largest logit, of its largest |logit|."""
    out = []
    for r in run["rows"]:
        s = sorted(r, reverse=True)
        out.append((s[0] - s[1]) / max(abs(x) for x in r))
    return out


# The bounds of the GPU's fast modes, of the largest |logit| of the exact CPU run, on the rows that follow the
# same tokens (common_rows).
# FAST_TOL: the GPU's fast kernels (QWEN36_METAL_EXACT unset) with the CPU's part of the run exact (EXACT): only
# the decode steps' products differ, f32 activations summed in another order, perhaps halves kept (the qwen36
# graph's fast kernels are held to 3e-4 of its exact ones; this leaves 30 times that for f16 KV or
# intermediates). It is under half the smallest top-two margin of SHORT's first FAST_FIRST_TOKENS rows
# (test_short_prompt_is_decisive), so within it those tokens cannot change.
# DEFAULT_TOL: the default settings, the GPU's fast kernels beside the CPU's fast ones (int8 activations against
# the blocks, BF16 and the KV as the engine keeps them by default); the CPU's own default settings come to 1.3%
# to 2.6% of its exact run on this fixture's three prompts (measured; test_default_settings_near_exact holds
# them to the same bound), so the GPU is allowed about twice that.
FAST_TOL = 1e-2
DEFAULT_TOL = 5e-2
FAST_FIRST_TOKENS = 3


class Runs(unittest.TestCase):
    maxDiff = None

    def assert_ran(self, run):
        tail = run["stderr"][-4000:]
        self.assertEqual(run["code"], 0, tail)
        self.assertEqual(len(run["rows"]), run["n_new"], tail)   # a DUMP row per sampled token
        self.assertTrue(all(math.isfinite(x) for r in run["rows"] for x in r), "logits not finite\n" + tail)
        self.assertTrue(run["text"], "no text on stdout\n" + tail)

    def assert_same(self, a, b, what):
        self.assertEqual(a["tokens"], b["tokens"], what)
        self.assertEqual(a["text"], b["text"], what)

    def assert_near(self, ref, run, tol, what):
        rows = common_rows(ref, run)
        gap, top = max_gap(ref["rows"][:rows], run["rows"][:rows])
        self.assertLessEqual(gap, tol * top, f"{what}: logits differ by {gap:.3g} of {top:.3g} over {rows} rows")


@unittest.skipUnless(ENGINE, "make -C c test-qwen38-metal runs it (QWEN38_METAL_ENGINE)")
class Qwen38CpuTest(Runs):
    """The CPU engine on the fixture: what the Metal comparison stands on."""

    def test_model_folder(self):
        import json
        snap = fixture()
        for name in ("config.json", "generation_config.json", "gguf.json", "tokenizer.json", "tokenizer_config.json",
                     "model.gguf"):
            self.assertTrue(os.path.isfile(os.path.join(snap, name)), name)
        with open(os.path.join(snap, "config.json")) as f:
            cfg = json.load(f)
        self.assertEqual(cfg["model_type"], "qwen4_moe_text")
        self.assertEqual(cfg["num_hidden_layers"], LAYERS)
        self.assertEqual(cfg["vocab_size"], VOCAB)
        self.assertEqual([t == "full_attention" for t in cfg["layer_types"]], [i in ATTN for i in range(LAYERS)])
        self.assertEqual(cfg["ple_layer_ids"], [PLE_LAYER + 1])
        self.assertEqual((cfg["indexer_budget"], cfg["indexer_compress_ratio"], cfg["indexer_kv_heads"]),
                         (IDX_BUDGET, IDX_RATIO, 1))
        self.assertEqual(cfg["ple_embed_dim"], PLE_DIM)
        self.assertNotIn("mtp_num_hidden_layers", cfg)
        with open(os.path.join(snap, "gguf.json")) as f:
            link = json.load(f)
        self.assertEqual((link["format"], link["mode"], link["arch"]), ("colibri-gguf-v1", "link", "qwen4exp"))

    def test_prompt_lengths(self):
        """The prompts are where the Metal class needs them against the indexer's budget."""
        limit = IDX_BUDGET + IDX_RATIO   # from here on a position keeps budget / ratio blocks only
        for prompt, n_new, where in ((SHORT, N_SHORT, "within"), (CROSS, N_CROSS, "across"), (LONG, N_LONG, "past")):
            run = run_engine(prompt, 1, CPU)
            self.assertEqual(run["code"], 0, run["stderr"][-3000:])
            first, last = run["prompt_tokens"], run["prompt_tokens"] + n_new - 1   # rows the first, last step sees
            self.assertEqual((first < limit, last < limit), {"within": (True, True), "across": (True, False),
                                                             "past": (False, False)}[where], (prompt, first, last))

    def test_short_prompt_is_decisive(self):
        """FAST_TOL's token check: SHORT's first tokens win by more than twice the bound."""
        run = run_engine(SHORT, N_SHORT, CPU, EXACT)
        self.assert_ran(run)
        self.assertGreater(min(margins(run)[:FAST_FIRST_TOKENS]), 2 * FAST_TOL)

    def test_loads_every_tensor_and_generates(self):
        run = run_engine(SHORT, N_SHORT, CPU, {"GGUF_STRICT": "1"})
        self.assert_ran(run)
        self.assertNotIn("[gguf] not used by the engine", run["stderr"])
        self.assertIn("PLE=1", run["stderr"])
        self.assertNotIn("graph ready", run["stderr"])
        # a model, not a constant: the logits move with the context and are not flat
        self.assertGreater(len({tuple(r) for r in run["rows"]}), 1)
        self.assertGreater(max(run["rows"][0]) - min(run["rows"][0]), 1.0)

    def test_deterministic(self):
        for prompt, n_new in ((SHORT, N_SHORT), (CROSS, N_CROSS), (LONG, N_LONG)):
            for env in ({}, EXACT):
                a, b = run_engine(prompt, n_new, CPU, env), run_engine(prompt, n_new, CPU, env)
                self.assert_ran(a)
                self.assert_ran(b)
                self.assert_same(a, b, f"{prompt!r} {env}")
                self.assertEqual(a["rows"], b["rows"], f"{prompt!r} {env}: the logits' bits")

    def test_default_settings_near_exact(self):
        """DEFAULT_TOL's footing: the CPU's default settings against its exact ones."""
        for prompt, n_new in ((SHORT, N_SHORT), (CROSS, N_CROSS), (LONG, N_LONG)):
            exact, default = run_engine(prompt, n_new, CPU, EXACT), run_engine(prompt, n_new, CPU)
            self.assert_ran(exact)
            self.assert_ran(default)
            self.assert_near(exact, default, DEFAULT_TOL, f"{prompt!r}: the CPU's default settings")


STEPS_LINE = "no '[qwen38-metal] decode steps on the GPU' line"


@unittest.skipUnless(ENGINE, "make -C c test-qwen38-metal METAL=1 runs it (QWEN38_METAL_ENGINE)")
class Qwen38MetalTest(Runs):
    """The Metal decode path against the CPU engine on the same file."""

    @classmethod
    def setUpClass(cls):
        probe = run_engine(SHORT, 2, EXACT, GPU_EXACT)
        if probe["code"] != 0:
            raise AssertionError("the engine failed on the fixture:\n" + probe["stderr"][-3000:])
        if "[qwen38-metal] graph ready" not in probe["stderr"]:
            said = [line for line in probe["stderr"].splitlines() if "[qwen38-metal]" in line]
            raise unittest.SkipTest("the Metal path does not run: " + (" | ".join(said) if said else
                                    "not a METAL=1 engine (make -C c clean, then make -C c qwen38 METAL=1)"))
        cls.cpu = {}

    def cpu_exact(self, prompt, n_new, ties=False):
        key = (prompt, n_new, ties)
        if key not in self.cpu:
            run = run_engine(prompt, n_new, CPU, EXACT, ties=ties)
            self.assert_ran(run)
            self.assertNotIn("graph ready", run["stderr"], "COLI_METAL=0 leaves the Metal path off")
            self.cpu[key] = run
        return self.cpu[key]

    def gpu_run(self, prompt, n_new, *envs, cap=None, ties=False):
        run = run_engine(prompt, n_new, *envs, cap=cap, ties=ties)
        self.assert_ran(run)
        self.assertIn("[qwen38-metal] graph ready", run["stderr"])
        self.assertIsNotNone(run["gpu_steps"], STEPS_LINE + "\n" + run["stderr"][-3000:])
        return run

    def assert_every_step(self, run, what):
        """Every forward on the GPU: the prompt's, in one segment, and the n_new - 1 decode steps after it."""
        tail = what + "\n" + run["stderr"][-3000:]
        self.assertEqual(run["gpu_steps"], (run["n_new"], 0), tail)
        self.assertEqual(run["gpu_forwards"], (run["n_new"] - 1, 0, 1, run["prompt_tokens"], 1), tail)

    def assert_exact(self, prompt, n_new, every_step, *envs, cpu=None, cap=None, ties=False):
        """every_step: all decode steps on the GPU (assert_every_step), else some."""
        cpu = cpu or self.cpu_exact(prompt, n_new, ties)
        gpu = self.gpu_run(prompt, n_new, EXACT, GPU_EXACT, *envs, cap=cap, ties=ties)
        n, declined = gpu["gpu_steps"]
        what = f"{prompt!r}: {n} decode steps on the GPU, {declined} declined"
        self.assert_same(cpu, gpu, what)
        gap, top = max_gap(cpu["rows"], gpu["rows"])
        self.assertLessEqual(gap, 1e-4 * top, f"{what}: logits differ by {gap:.3g} of {top:.3g}")
        last_gap, last_top = max_gap(cpu["rows"][-1:], gpu["rows"][-1:])
        self.assertLessEqual(last_gap, 1e-4 * last_top,
                             f"{what}: the last logits differ by {last_gap:.3g} of {last_top:.3g}")
        if every_step:
            self.assert_every_step(gpu, what)
        else:
            self.assertGreater(n, 0, what)
        return gpu

    def assert_checked(self, gpu, what):
        """Q38_METAL_QSA_CHECK's counts: a selection checked for every layer step that selected, none differing
        from the CPU's, no score, block key or index query with other bits. The counts."""
        self.assertIsNotNone(gpu["check"], what + ": no QSA check line\n" + gpu["stderr"][-3000:])
        layers, differ, ties, scores, n_scores, keys, n_keys, queries = gpu["check"]
        self.assertEqual(layers, gpu["qsa_layers"], what)
        self.assertGreater(layers, 0, what)
        self.assertEqual((differ, scores, keys, queries), (0, 0, 0, 0), f"{what}: {gpu['check']}")
        self.assertGreater(n_scores, 0, what)
        return gpu["check"]

    def assert_qsa(self, run, what):
        """QSA's selection on the GPU for every row past the budget, the prompt's (all on the GPU) and the decode
        steps' (qsa_rows)."""
        p, n = run["prompt_tokens"], run["n_new"]
        self.assertEqual((run["qsa_layers"], run["qsa_prompt"]),
                         (qsa_rows(0, p + n - 2) * len(ATTN), qsa_rows(0, p - 1) * len(ATTN)), what)

    def test_exact_matches_the_cpu_within_the_budget(self):
        """The prompt on the GPU (its rows and the KV rows its decode steps read), every block kept."""
        gpu = self.assert_exact(SHORT, N_SHORT, True)
        self.assertEqual(gpu["qsa_layers"], 0, "every block kept: no selection")

    def test_exact_matches_the_cpu_across_the_budget(self):
        """Steps on the GPU, then past the budget: QSA's selection on the GPU from the step that needs it."""
        gpu = self.assert_exact(CROSS, N_CROSS, True)
        self.assertGreater(gpu["qsa_layers"], 0)
        self.assertEqual(gpu["qsa_prompt"], 0)
        self.assert_qsa(gpu, "across the budget")

    def test_exact_matches_the_cpu_past_the_budget(self):
        """Past the budget from the prompt on: the prompt's rows past it select on the GPU, each its own blocks."""
        gpu = self.assert_exact(LONG, N_LONG, True)
        self.assertGreater(gpu["qsa_prompt"], 0)
        self.assert_qsa(gpu, "past the budget")

    def test_selection_drops_blocks(self):
        """DROP_NEW tokens past LONG: up to DROP_BLOCKS blocks of which each step keeps IDX_BUDGET / IDX_RATIO; the
        selection the CPU's (Q38_METAL_QSA_CHECK), the KV rows the host's own (wrapped), the text the CPU's."""
        self.assertGreater(DROP_BLOCKS, 2 * IDX_BUDGET // IDX_RATIO)
        gpu = self.assert_exact(LONG, DROP_NEW, True, CHECK_ON)
        self.assert_qsa(gpu, "QSA past the budget")
        self.assert_checked(gpu, "QSA past the budget")
        self.assertIsNotNone(gpu["kv_mib"], gpu["stderr"][-3000:])
        self.assertGreater(gpu["kv_mib"][0], 0)
        self.assertEqual(gpu["kv_mib"][1], 0)

    def test_selection_with_mirrored_kv(self):
        """Q38_METAL_KV_WRAP=0: the KV rows in the GPU's own buffers, the host's uploaded and written back."""
        gpu = self.assert_exact(LONG, DROP_NEW, True, CHECK_ON, {"Q38_METAL_KV_WRAP": "0"})
        self.assert_checked(gpu, "QSA with mirrored KV rows")
        self.assertEqual(gpu["kv_mib"][0], 0)
        self.assertGreater(gpu["kv_mib"][1], 0)

    def test_selection_ties(self):
        """write_fixture(ties=True): most blocks score 0 and the cut falls among equal scores; the lower blocks
        are kept, on the GPU as on the CPU."""
        gpu = self.assert_exact(LONG, DROP_NEW, True, CHECK_ON, ties=True)
        layers, _, ties, *_ = self.assert_checked(gpu, "QSA through equal scores")
        self.assertGreater(ties, layers // 4, f"{ties} of {layers} selections cut through equal scores")

    def test_selection_with_cpu_steps_between(self):
        """Every third step on the CPU past the budget (Q38_METAL_DECLINE_EVERY=3): the block keys of the rows the
        CPU wrote made again, the KV rows handed over both ways (mirrored and wrapped)."""
        for env in ({}, {"Q38_METAL_KV_WRAP": "0"}):
            gpu = self.assert_exact(LONG, DROP_NEW, False, CHECK_ON, {"Q38_METAL_DECLINE_EVERY": "3"}, env)
            self.assertGreater(gpu["gpu_steps"][1], 1, env)
            self.assert_checked(gpu, f"QSA with CPU steps between {env}")

    def test_routed_experts_on_the_gpu(self):
        """Every layer of every GPU step computes its routed experts on the GPU (the CPU picks and loads them)."""
        gpu = self.gpu_run(SHORT, N_SHORT, EXACT, GPU_EXACT)
        self.assertIn("the routed experts on the GPU", gpu["stderr"])
        self.assertEqual(gpu["moe_layers"], (gpu["gpu_steps"][0] * LAYERS, 0), gpu["stderr"][-3000:])
        self.assertEqual(gpu["gpu_forwards"][2], 1, "the prompt's experts on the GPU too")

    def test_exact_with_a_small_cache(self):
        """SMALL_CACHE slots a layer: experts read from the file during the GPU's steps into slots it reads, others
        evicted; the CPU's text and logits as with the same cache on the CPU."""
        gpu = self.assert_exact(CROSS, N_CROSS, True, cpu=self.cpu_small_cache(), cap=SMALL_CACHE)
        self.assertEqual(gpu["moe_layers"][1], 0, gpu["stderr"][-3000:])

    def test_exact_with_the_experts_on_the_cpu(self):
        """Q38_METAL_EXPERTS=0: phase 1's split, the routed experts on the CPU, the rest of the step on the GPU."""
        gpu = self.assert_exact(SHORT, N_SHORT, True, {"Q38_METAL_EXPERTS": "0"})
        self.assertIn("the routed experts stay on the CPU: Q38_METAL_EXPERTS=0", gpu["stderr"])
        self.assertIsNone(gpu["moe_layers"])

    def test_exact_with_cpu_steps_between(self):
        """Every third step on the CPU (Q38_METAL_DECLINE_EVERY=3): the slots both read, the state handed over."""
        self.assert_exact(CROSS, N_CROSS, False, {"Q38_METAL_DECLINE_EVERY": "3"}, cap=SMALL_CACHE,
                          cpu=self.cpu_small_cache())

    def cpu_small_cache(self):
        if "small" not in self.cpu:
            run = run_engine(CROSS, N_CROSS, CPU, EXACT, cap=SMALL_CACHE)
            self.assert_ran(run)
            self.cpu["small"] = run
        return self.cpu["small"]

    def test_prompt_in_segments(self):
        """Q38_METAL_PROMPT_ROWS=8: LONG's 57 rows in 8 segments, the DeltaNet and PLE state, the KV rows and the
        block keys carried from one to the next; every prompt row's selection the CPU's."""
        gpu = self.assert_exact(LONG, DROP_NEW, False, CHECK_ON, SEGMENTS, BY_SEGMENT)
        self.assertEqual(gpu["gpu_steps"], (DROP_NEW, 0), gpu["stderr"][-3000:])
        self.assertEqual(gpu["gpu_forwards"], (DROP_NEW - 1, 0, 1, gpu["prompt_tokens"], -(-gpu["prompt_tokens"] // 8)))
        self.assert_qsa(gpu, "a prompt in segments")
        self.assert_checked(gpu, "a prompt in segments")
        self.assertEqual(gpu["moe_layers"], ((DROP_NEW - 1 + gpu["gpu_forwards"][4]) * LAYERS, 0))

    def test_prompt_layer_by_layer(self):
        """Q38_METAL_LAYER_ROWS: LONG's 57 rows in segments of 8, every segment through a layer before the next layer
        (one chunk of 64 rows, or chunks of 24: 24, 24, 9), the layer's experts found once a chunk. Exact: the CPU's
        tokens and logits, every prompt row's selection the CPU's, and the bits of the same prompt segment by segment
        (Q38_METAL_LAYER_ROWS=0), with every expert cached and with SMALL_CACHE (groups of half the cache over the
        chunk's rows; fewer misses than segment by segment); the host's streams wrapped in place, or copied
        (Q38_METAL_KV_WRAP=0)."""
        for cap in (None, SMALL_CACHE):
            cpu = self.cpu_small_long(cap)
            seg = self.gpu_run(LONG, DROP_NEW, EXACT, GPU_EXACT, SEGMENTS, BY_SEGMENT, cap=cap)
            self.assertIsNone(LAYER_MAJOR.search(seg["stderr"]), "Q38_METAL_LAYER_ROWS=0: segment by segment")
            for rows, chunks in (("64", 1), ("24", 3)):
                for env in ({}, {"Q38_METAL_KV_WRAP": "0"}):
                    what = f"cap {cap}, chunks of {rows} rows {env}"
                    gpu = self.assert_exact(LONG, DROP_NEW, False, CHECK_ON, SEGMENTS, {"Q38_METAL_LAYER_ROWS": rows},
                                            env, cpu=cpu, cap=cap)
                    self.assertEqual(gpu["gpu_steps"], (DROP_NEW, 0), what)
                    self.assertEqual(gpu["gpu_forwards"], (DROP_NEW - 1, 0, 1, gpu["prompt_tokens"], 8), what)
                    self.assert_checked(gpu, what)
                    lm = LAYER_MAJOR.search(gpu["stderr"])
                    self.assertIsNotNone(lm, what + "\n" + gpu["stderr"][-3000:])
                    self.assertEqual(tuple(map(int, lm.groups())), (chunks, 8, 0 if env else 1), what)
                    self.assertEqual(gpu["moe_layers"], ((DROP_NEW - 1 + chunks) * LAYERS, 0), what)
                    self.assertEqual(gpu["rows"], seg["rows"], f"{what}: the logits' bits segment by segment")
                    if cap:
                        self.assertLess(gpu["hits"][1], seg["hits"][1], f"{what}: misses {gpu['hits']} {seg['hits']}")

    def test_prompt_layer_by_layer_fast(self):
        """The fast kernels layer by layer: the experts' products on a chunk's rows (the matrix units' tiles), within
        FAST_TOL of the CPU while the tokens are its, and the segments' tokens."""
        cpu = self.cpu_exact(LONG, DROP_NEW)
        seg = self.gpu_run(LONG, DROP_NEW, EXACT, SEGMENTS, BY_SEGMENT)
        gpu = self.gpu_run(LONG, DROP_NEW, EXACT, SEGMENTS, {"Q38_METAL_LAYER_ROWS": "64"})
        self.assertIsNotNone(LAYER_MAJOR.search(gpu["stderr"]), gpu["stderr"][-3000:])
        self.assert_near(cpu, gpu, FAST_TOL, "the GPU's fast kernels layer by layer")
        self.assertEqual(gpu["tokens"], seg["tokens"])

    def test_prompt_on_the_cpu_then_decode_on_the_gpu(self):
        """Q38_METAL_PROMPT=0: the prompt the CPU's (its DeltaNet and PLE state, KV rows and n-gram history handed
        to the GPU), every decode step the GPU's; with mirrored KV rows too."""
        for env in ({}, {"Q38_METAL_KV_WRAP": "0"}):
            gpu = self.assert_exact(LONG, DROP_NEW, False, CHECK_ON, {"Q38_METAL_PROMPT": "0"}, env)
            self.assertEqual(gpu["gpu_steps"], (DROP_NEW - 1, 1), env)
            self.assertEqual(gpu["gpu_forwards"][1:3], (0, 0), env)
            self.assertEqual(gpu["qsa_prompt"], 0, env)
            self.assert_checked(gpu, f"a CPU prompt {env}")

    def test_prompt_on_the_gpu_then_steps_on_the_cpu(self):
        """Q38_METAL_DECLINE_EVERY=1: the prompt the GPU's, every decode step the CPU's from its state (synced back),
        the KV rows it wrote (wrapped or written back from a mirror)."""
        for env in ({}, {"Q38_METAL_KV_WRAP": "0"}):
            gpu = self.assert_exact(LONG, N_LONG, False, {"Q38_METAL_DECLINE_EVERY": "1"}, env)
            self.assertEqual(gpu["gpu_steps"], (1, N_LONG - 1), env)
            self.assertEqual(gpu["gpu_forwards"][2], 1, env)

    def lookup_ref(self, text, n, cap=None):
        """(prompt ids, full ids): text's bytes, and the n ids the exact CPU chooses after them (prompt lookup's
        forced drafts take them, COLI_LOOKUP_FORCE)."""
        key = ("ref", text, n)
        if key not in self.cpu:
            ids = byte_ids(text)
            probe = run_engine("", n, CPU, EXACT, ref=(ids, ids + [0] * n), cap=cap)
            self.assertIsNotNone(probe["ids"], probe["stderr"][-3000:])
            self.cpu[key] = (ids, ids + probe["ids"])
        return self.cpu[key]

    def test_verifies_on_the_gpu(self):
        """Prompt lookup's verifies on the GPU: COLI_LOOKUP_FORCE takes the ref.json's ids as its drafts, up to five
        a verify, every one verified (COLI_SPEC_GATE=0): all right (accept), the first wrong in every other verify
        (mixed), a wrong row that moves (cycle), the third wrong (row3). A rejected draft swaps in the DeltaNet and
        PLE state the GPU copied after the last row that stood. The tokens and the logits' bits of plain decoding
        on the GPU (a verify's rows get a decode step's bits), in exact and fast mode; exact within 1e-4 of the
        CPU; with a cache of SMALL_CACHE slots and with mirrored KV rows too."""
        text, n = LONG, 24
        ref = self.lookup_ref(text, n)
        cpu = run_engine("", n, CPU, EXACT, ref=ref)
        self.assert_ran(cpu)
        for mode, extra, cap in ((GPU_EXACT, {}, None), ({}, {}, None), (GPU_EXACT, {}, SMALL_CACHE),
                                 (GPU_EXACT, {"Q38_METAL_KV_WRAP": "0"}, None)):
            what = f"{mode} {extra} cap {cap}"
            plain = run_engine("", n, EXACT, mode, extra, ref=ref, cap=cap)
            self.assert_ran(plain)
            self.assertEqual(plain["ids"], ref[1][len(ref[0]):], what)
            self.assertEqual(plain["gpu_forwards"][:3], (n - 1, 0, 1), what)
            if mode and cap is None:
                gap, top = max_gap(cpu["rows"], plain["rows"])
                self.assertLessEqual(gap, 1e-4 * top, f"{what}: {gap:.3g} of {top:.3g}")
            for force in ("accept", "mixed", "cycle", "row3"):
                spec = run_engine("", n, EXACT, mode, extra, {"COLI_LOOKUP": "1", "COLI_LOOKUP_FORCE": force,
                                                              "COLI_SPEC_GATE": "0"}, ref=ref, cap=cap)
                self.assert_ran(spec)
                self.assertIsNotNone(spec["lookup"], spec["stderr"][-3000:])
                right, verified, verifies = spec["lookup"]
                self.assertGreater(verified, verifies, f"{what} {force}: verifies of more than one draft")
                self.assertEqual(right == verified, force == "accept", f"{what} {force}")
                self.assertEqual(spec["gpu_steps"][1], 0, f"{what} {force}: every forward on the GPU")
                self.assertEqual(spec["gpu_forwards"][1], verifies, f"{what} {force}")
                self.assertEqual(spec["ids"], plain["ids"], f"{what} {force}")
                self.assertEqual(spec["rows"], plain["rows"], f"{what} {force}: the logits' bits")

    def test_verifies_on_the_cpu(self):
        """Q38_METAL_VERIFY=0: lookup's verifies the CPU's after the GPU's prompt (the GPU's state synced back
        before the first, the host's copy taken up after a rejected draft); the tokens of plain decoding on the
        GPU, the logits within 1e-4."""
        text, n = LONG, 24
        ref = self.lookup_ref(text, n)
        plain = run_engine("", n, EXACT, GPU_EXACT, ref=ref)
        self.assert_ran(plain)
        for force in ("mixed", "cycle"):
            spec = run_engine("", n, EXACT, GPU_EXACT, {"Q38_METAL_VERIFY": "0", "COLI_LOOKUP": "1",
                                                        "COLI_LOOKUP_FORCE": force, "COLI_SPEC_GATE": "0"}, ref=ref)
            self.assert_ran(spec)
            right, verified, verifies = spec["lookup"]
            self.assertLess(right, verified, force)
            self.assertEqual(spec["gpu_steps"][1], verifies, f"{force}: the verifies declined")
            self.assertEqual(spec["gpu_forwards"][1:3], (0, 1), f"{force}: the prompt the GPU's, no verify")
            self.assertEqual(spec["ids"], plain["ids"], force)
            gap, top = max_gap(plain["rows"], spec["rows"])
            self.assertLessEqual(gap, 1e-4 * top, f"{force}: {gap:.3g} of {top:.3g}")

    # ---- phase 5: decode steps and verifies ahead of their routers (Q38_METAL_AHEAD) ----------------------

    def assert_ahead_ok(self, run, what):
        """No kernel without the gate encoded ahead, and the GPU's expf the host's on the start's sample."""
        self.assertNotIn("has no gate", run["stderr"], what)
        self.assertNotIn("differs from this host's", run["stderr"], what)
        self.assertNotIn("Q38_METAL_AHEAD: the gate names", run["stderr"], what)

    def ahead_pair(self, prompt, n_new, *envs, cap=None, on=None):
        """The same run ahead of the routers (the default, or the env on) and waiting (Q38_METAL_AHEAD=0): (ahead,
        waiting)."""
        ahead = self.gpu_run(prompt, n_new, *envs, *([on] if on else []), cap=cap)
        wait = self.gpu_run(prompt, n_new, *envs, WAIT, cap=cap)
        self.assertIsNotNone(ahead["ahead"], "no ahead line\n" + ahead["stderr"][-3000:])
        self.assertIsNone(wait["ahead"], "Q38_METAL_AHEAD=0 runs nothing ahead")
        self.assert_ahead_ok(ahead, f"{prompt!r} {envs} cap {cap}")
        return ahead, wait

    def test_ahead_whole_step_bits(self):
        """Every expert cached: a decode step is one batch, routed on the GPU (q38_route_row's bits) and its experts
        found by the table; the logits the waiting path's bit for bit, exact and fast, and its cache's books."""
        for mode in (GPU_EXACT, {}):
            ahead, wait = self.ahead_pair(CROSS, N_CROSS, EXACT, mode)
            what = f"whole steps {mode}"
            self.assertEqual(ahead["rows"], wait["rows"], f"{what}: the logits' bits")
            self.assert_same(ahead, wait, what)
            forwards, pipelined, windows, layers, stops = ahead["ahead"]
            self.assertEqual(forwards, N_CROSS - 1, what)
            self.assertEqual(pipelined, 0, f"{what}: every layer's cache holds its experts")
            self.assertEqual(layers + stops, forwards * LAYERS, what)
            self.assertGreater(layers, stops, what)
            self.assertLessEqual(windows, forwards + stops, what)
            self.assertEqual(ahead["hits"], wait["hits"], f"{what}: the cache's books")
            self.assertEqual(ahead["moe_layers"], wait["moe_layers"], what)

    def test_ahead_windows_stop_at_misses(self):
        """Q38_METAL_AHEAD_WINDOW=N: windows of N layers with a small cache, a miss in the middle of one stopping it
        (the layers after it encoded again); the logits the waiting path's bit for bit, and the cache's hits and
        misses exactly its own (the same loads and evictions in the same order); past the budget too, QSA's
        selections the CPU's."""
        for cap, window in ((SMALL_CACHE, 8), (20, 3), (26, 8)):
            env = {"Q38_METAL_AHEAD_WINDOW": str(window)}
            ahead, wait = self.ahead_pair(LONG, DROP_NEW, EXACT, GPU_EXACT, env, CHECK_ON, cap=cap)
            what = f"cap {cap} windows of {window}"
            self.assertEqual(ahead["rows"], wait["rows"], f"{what}: the logits' bits")
            self.assertEqual(ahead["hits"], wait["hits"], f"{what}: the cache's books")
            forwards, pipelined, windows, layers, stops = ahead["ahead"]
            self.assertEqual(pipelined, 0, what)
            self.assertGreater(stops, 0, what)
            self.assertEqual(layers + stops, forwards * LAYERS, what)
            self.assert_checked(ahead, what)
            if cap > SMALL_CACHE:
                self.assertGreater(layers, 0, what)

    def test_ahead_pipelined_small_cache(self):
        """Q38_METAL_AHEAD=1 with a cache of SMALL_CACHE or 20 slots a layer: layer by layer, each layer's experts
        guessed early and the guessed misses read while its trunk runs, a choice still missing stopping the step;
        the logits the waiting path's bit for bit, exact and fast, the CPU's within 1e-4 in exact mode; every
        choice counted once (hits and misses add up to the waiting run's), the reads ahead that a router took
        counted as misses. Unasked, a cache that short waits (no forward ahead)."""
        unasked = self.gpu_run(LONG, DROP_NEW, EXACT, GPU_EXACT, cap=SMALL_CACHE)
        self.assertIsNone(unasked["ahead"], "a short cache waits unless asked")
        self.assertIn("they wait for their routers", unasked["stderr"])
        for cap in (SMALL_CACHE, 20):
            for mode in (GPU_EXACT, {}):
                ahead, wait = self.ahead_pair(LONG, DROP_NEW, EXACT, mode, CHECK_ON, cap=cap, on=PIPE)
                what = f"pipelined, cap {cap} {mode}"
                self.assertEqual(ahead["rows"], wait["rows"], f"{what}: the logits' bits")
                self.assert_same(ahead, wait, what)
                forwards, pipelined, windows, layers, stops = ahead["ahead"]
                self.assertEqual(pipelined, forwards, what)
                self.assertEqual(forwards, DROP_NEW - 1, what)
                self.assertGreater(stops, 0, what)
                self.assertGreater(layers, 0, what)
                self.assertEqual(sum(ahead["hits"]), sum(wait["hits"]), f"{what}: every choice counted once")
                read, used = ahead["read_ahead"]
                self.assertGreater(used, 0, what)
                self.assertLessEqual(used, read, what)
                self.assert_checked(ahead, what)
            cpu = self.cpu_small_long(cap)
            gap, top = max_gap(cpu["rows"], ahead["rows"])
            self.assert_same(cpu, ahead, f"cap {cap}: the CPU's")
            self.assertLessEqual(gap, 1e-4 * top, f"cap {cap}: {gap:.3g} of {top:.3g}")

    def cpu_small_long(self, cap):
        key = ("long", cap)
        if key not in self.cpu:
            run = run_engine(LONG, DROP_NEW, CPU, EXACT, cap=cap)
            self.assert_ran(run)
            self.cpu[key] = run
        return self.cpu[key]

    def test_ahead_verifies(self):
        """Prompt lookup's verifies ahead of their routers (up to six rows a forward; the cache whole: windows, small:
        pipelined, Q38_METAL_AHEAD=1): the tokens and the logits' bits of plain decoding ahead, which are the
        waiting path's."""
        text, n = LONG, 24
        ref = self.lookup_ref(text, n)
        for cap in (None, SMALL_CACHE):
            plain = run_engine("", n, EXACT, GPU_EXACT, PIPE, ref=ref, cap=cap)
            wait = run_engine("", n, EXACT, GPU_EXACT, WAIT, ref=ref, cap=cap)
            self.assert_ran(plain)
            self.assert_ran(wait)
            self.assertEqual(plain["rows"], wait["rows"], f"cap {cap}: plain decoding ahead and waiting")
            for force in ("mixed", "cycle"):
                spec = run_engine("", n, EXACT, GPU_EXACT, PIPE, {"COLI_LOOKUP": "1", "COLI_LOOKUP_FORCE": force,
                                                                 "COLI_SPEC_GATE": "0"}, ref=ref, cap=cap)
                what = f"cap {cap} {force}"
                self.assert_ran(spec)
                self.assert_ahead_ok(spec, what)
                right, verified, verifies = spec["lookup"]
                self.assertGreater(verifies, 0, what)
                self.assertEqual(spec["gpu_forwards"][1], verifies, what)
                self.assertGreaterEqual(spec["ahead"][0], verifies, f"{what}: the verifies ran ahead too")
                self.assertEqual(spec["ids"], plain["ids"], what)
                self.assertEqual(spec["rows"], plain["rows"], f"{what}: the logits' bits")

    def test_prompt_routed_on_the_gpu(self):
        """A prompt's rows (Q38_METAL_ROUTE_ROWS and more) routed on the GPU, the CPU reading the choices: the same
        bits as the CPU routing them (Q38_METAL_ROUTE_ROWS=0), with the cache whole and small."""
        for cap in (None, SMALL_CACHE):
            gpu = self.gpu_run(LONG, N_LONG, EXACT, GPU_EXACT, WAIT, cap=cap)
            cpu = self.gpu_run(LONG, N_LONG, EXACT, GPU_EXACT, WAIT, {"Q38_METAL_ROUTE_ROWS": "0"}, cap=cap)
            self.assertEqual(gpu["rows"], cpu["rows"], f"cap {cap}: the logits' bits")
            self.assertEqual(gpu["hits"], cpu["hits"], f"cap {cap}: the cache's books")

    # ---- phase 6: the MTP head on the GPU (q38m_mtp_rows) -------------------------------------------------

    def assert_records(self, cpu, gpu, what):
        """The head's draft records (Q38_MTP_DUMP): as many, at the same rows with the same tokens, each record's
        logits within 1e-5 of its largest |logit| of the CPU's."""
        self.assertGreater(len(cpu["mtp_records"]), 0, what + ": no draft records\n" + cpu["stderr"][-2000:])
        self.assertEqual([r[:2] for r in gpu["mtp_records"]], [r[:2] for r in cpu["mtp_records"]], what)
        for (row, _, a), (_, _, b) in zip(cpu["mtp_records"], gpu["mtp_records"]):
            gap, top = max_gap([a], [b])
            self.assertLessEqual(gap, 1e-5 * top, f"{what}: the draft at row {row}: {gap:.3g} of {top:.3g}")

    def assert_head_on_gpu(self, run, what):
        """Every pass of the MTP head on the GPU (the `MTP head on the GPU` exit line), the drafts the run verified
        made there (a first draft's pass writes a record, a deeper one's none)."""
        self.assertIsNotNone(run["mtp_gpu"], what + "\n" + run["stderr"][-3000:])
        passes, rows, drafts, host = run["mtp_gpu"]
        self.assertGreater(passes, 0, what)
        self.assertGreaterEqual(rows, passes, what)
        self.assertEqual(host, 0, what)
        self.assertEqual(drafts, run["mtp"][1], what)
        self.assertGreaterEqual(drafts, len(run["mtp_records"]), what)

    def mtp_ref(self, text, n):
        """(prompt ids, full ids) on the fixture with an MTP head: the n ids the exact CPU chooses after text (the
        forced modes' oracle, Q38_MTP_FORCE)."""
        key = ("mtp ref", text, n)
        if key not in self.cpu:
            ids = byte_ids(text)
            probe = run_engine("", n, CPU, EXACT, MTP_OFF, ref=(ids, ids + [0] * n), mtp=True)
            self.assertIsNotNone(probe["ids"], probe["stderr"][-3000:])
            self.cpu[key] = (ids, ids + probe["ids"])
        return self.cpu[key]

    def test_mtp_head_exact(self):
        """The MTP head's passes on the GPU (Q38_MTP=1, the fixture with a head): its input, its attention layer
        past the budget (QSA's selection over its own index keys), its routed experts from its own cache's slots,
        its mixer and lm_head. Exact: its draft logits within 1e-5 of the CPU head's at every draft, the model's
        tokens, text and logits the CPU's; with mirrored KV rows and with SMALL_CACHE slots a layer too."""
        cpu = run_engine(LONG, 24, CPU, EXACT, MTP_ON, mtp=True)
        self.assert_ran(cpu)
        self.assertIsNotNone(cpu["mtp"], cpu["stderr"][-3000:])
        for extra, cap in (({}, None), ({"Q38_METAL_KV_WRAP": "0"}, None), ({}, SMALL_CACHE)):
            what = f"{extra} cap {cap}"
            gpu = run_engine(LONG, 24, EXACT, GPU_EXACT, MTP_ON, extra, cap=cap, mtp=True)
            self.assert_ran(gpu)
            self.assert_head_on_gpu(gpu, what)
            self.assert_same(cpu, gpu, what)
            gap, top = max_gap(cpu["rows"], gpu["rows"])
            self.assertLessEqual(gap, 1e-4 * top, f"{what}: {gap:.3g} of {top:.3g}")
            self.assertEqual(gpu["mtp"], cpu["mtp"], what)
            self.assert_records(cpu, gpu, what)

    def test_mtp_drafts_on_the_gpu(self):
        """The head's drafts forced (Q38_MTP_FORCE: every one right, every other first wrong, every one rejected, a
        wrong row that moves): verifies on the GPU, a rejected draft rolling the DeltaNet and PLE state back on the
        GPU, the head's tail rows (a deeper draft's) written again by the settled pairs. The tokens and the logits'
        bits of plain decoding on the GPU (Q38_MTP=0), in exact and fast mode; exact, the head's draft logits within
        1e-5 of the CPU head's under the same forcing."""
        n = 24
        ref = self.mtp_ref(LONG, n)
        for mode in (GPU_EXACT, {}):
            plain = run_engine("", n, EXACT, mode, MTP_OFF, ref=ref, mtp=True)
            self.assert_ran(plain)
            self.assertEqual(plain["ids"], ref[1][len(ref[0]):], f"{mode}")
            for force in ("accept", "mixed", "reject", "cycle"):
                what = f"{mode} {force}"
                spec = run_engine("", n, EXACT, mode, MTP_ON, {"Q38_MTP_FORCE": force}, ref=ref, mtp=True)
                self.assert_ran(spec)
                self.assert_head_on_gpu(spec, what)
                right, drafts = spec["mtp"]
                self.assertGreater(drafts, 0, what)
                if force == "accept":
                    self.assertEqual(right, drafts, what)
                elif force == "reject":
                    self.assertEqual(right, 0, what)
                else:
                    self.assertTrue(0 < right < drafts, f"{what}: {right} of {drafts}")
                self.assertEqual(spec["gpu_steps"][1], 0, f"{what}: every forward on the GPU")
                self.assertGreater(spec["gpu_forwards"][1], 0, f"{what}: verifies")
                self.assertEqual(spec["ids"], plain["ids"], what)
                self.assertEqual(spec["rows"], plain["rows"], f"{what}: the logits' bits")
                if mode and force in ("mixed", "reject"):
                    cpu = run_engine("", n, CPU, EXACT, MTP_ON, {"Q38_MTP_FORCE": force}, ref=ref, mtp=True)
                    self.assert_ran(cpu)
                    self.assertEqual(cpu["mtp"], spec["mtp"], what)
                    self.assert_records(cpu, spec, what)

    def test_mtp_head_on_the_cpu(self):
        """Q38_METAL_MTP=0: the head's passes the CPU's beside the GPU's forwards (the head's KV rows the host's,
        the streams the GPU's): the same tokens and text, the CPU head's drafts."""
        cpu = run_engine(LONG, 24, CPU, EXACT, MTP_ON, mtp=True)
        gpu = run_engine(LONG, 24, EXACT, GPU_EXACT, MTP_ON, {"Q38_METAL_MTP": "0"}, mtp=True)
        self.assert_ran(gpu)
        self.assertIn("the MTP head's passes stay on the CPU: Q38_METAL_MTP=0", gpu["stderr"])
        self.assertIsNone(gpu["mtp_gpu"], gpu["stderr"][-3000:])
        self.assert_same(cpu, gpu, "the head on the CPU")
        self.assert_records(cpu, gpu, "the head on the CPU")

    def test_exact_is_deterministic(self):
        a, b = self.gpu_run(SHORT, N_SHORT, EXACT, GPU_EXACT), self.gpu_run(SHORT, N_SHORT, EXACT, GPU_EXACT)
        self.assert_same(a, b, "two exact GPU runs")
        self.assertEqual(a["rows"], b["rows"], "two exact GPU runs: the logits' bits")

    def test_fast_kernels_close_to_the_cpu(self):
        cpu, gpu = self.cpu_exact(SHORT, N_SHORT), self.gpu_run(SHORT, N_SHORT, EXACT)
        self.assert_every_step(gpu, "fast kernels")
        self.assertEqual(gpu["tokens"][:FAST_FIRST_TOKENS], cpu["tokens"][:FAST_FIRST_TOKENS])
        self.assert_near(cpu, gpu, FAST_TOL, "the GPU's fast kernels")

    def test_fast_kernels_past_the_budget(self):
        """The fast kernels with QSA's selection on the GPU: within FAST_TOL while the tokens are the CPU's."""
        cpu, gpu = self.cpu_exact(LONG, DROP_NEW), self.gpu_run(LONG, DROP_NEW, EXACT)
        self.assert_every_step(gpu, "fast kernels past the budget")
        self.assert_qsa(gpu, "fast kernels past the budget")
        self.assert_near(cpu, gpu, FAST_TOL, "the GPU's fast kernels past the budget")

    def test_default_settings_close_to_the_cpu(self):
        for prompt, n_new in ((SHORT, N_SHORT), (CROSS, N_CROSS), (LONG, N_LONG)):
            cpu, gpu = self.cpu_exact(prompt, n_new), self.gpu_run(prompt, n_new)
            self.assert_every_step(gpu, f"{prompt!r}: the default settings")
            self.assert_near(cpu, gpu, DEFAULT_TOL, f"{prompt!r}: the default settings")


if __name__ == "__main__":
    unittest.main()
