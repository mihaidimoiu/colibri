"""EMBED over qwen36's serve protocol, on the fixture test_qwen36_graph writes.

EMBED <id> <slot> <bytes> <pool> <ids> answers with one EMBEDDING frame (the
little-endian float32 of the pooled, L2-normalised final hidden state) and DONE
(docs/serve_protocol.md). The engine says it answers with `embed=<hidden>` in its
CAPS line, with its Metal graph too: the graph keeps every row's final residual
for an embedding's forward, and in exact mode its vector is the CPU engine's to
the tolerance the graph's own tests hold its logits to.

The fixture is random but fixed and written with the standard library only, so
this needs the engine and nothing else:

    make -C c qwen36
    make -C c qwen36-embed-serve-check

`make check` runs it when c/qwen36 is there and skips it otherwise;
QWEN36_EMBED_REQUIRED=1 (the make target sets it) turns the skip into a failure.
QWEN36_EMBED_ENGINE names another binary.
"""
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_qwen36_graph as graph_fixture   # noqa: E402  (write_fixture, the sizes)

C_DIR = Path(__file__).resolve().parent.parent
ENGINE = os.environ.get("QWEN36_EMBED_ENGINE") or str(
    C_DIR / ("qwen36.exe" if sys.platform == "win32" else "qwen36"))
REQUIRED = os.environ.get("QWEN36_EMBED_REQUIRED") == "1"
HIDDEN = graph_fixture.HIDDEN


def ids_of(text):
    """The fixture's tokenizer on letters and digits: one token a character (write_tokenizer)."""
    return [ord(ch) - 33 for ch in text]


class Engine:
    """qwen36 in serve mode: the CAPS line it announced, EMBED and SUBMIT one at a time."""

    def __init__(self, snap, **env):
        base = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "SNAP": snap,
                "TOK": os.path.join(snap, "tokenizer.json"), "Q36_MAXT": "4096", "Q36_EOS": "-1",
                "SERVE": "1", "SERVE_BATCH": "1"}
        if sys.platform == "win32":
            base.update({k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT")})
        base.update(env)
        self.err = tempfile.TemporaryFile()
        self.caps = {}
        self.p = subprocess.Popen([ENGINE, "8", "4"], env=base, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.err)
        ready = False
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("the serve engine ended: " + self.log()[-3000:])
            if b"READY" in line:
                ready = True
            elif ready and line.startswith(b"CAPS "):
                self.caps = dict(item.split("=", 1) for item in line.decode().split()[1:] if "=" in item)
            elif ready and line.startswith(b"STAT "):
                break

    def log(self):
        self.err.seek(0)
        return self.err.read().decode(errors="replace")

    def send(self, frame):
        self.p.stdin.write(frame)
        self.p.stdin.flush()

    def answer(self):
        """The frames up to the request's end: ("embedding", dim, bytes, done fields),
        ("text", bytes) or ("error", line)."""
        vector, dim, text = None, 0, b""
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("the serve engine ended: " + self.log()[-3000:])
            parts = line.split()
            if not parts:
                continue
            if parts[0] == b"EMBEDDING":
                dim, size = int(parts[2]), int(parts[3])
                vector = self.p.stdout.read(size)
                assert self.p.stdout.read(1) == b"\n", "an EMBEDDING payload ends on its newline"
            elif parts[0] == b"DATA":
                text += self.p.stdout.read(int(parts[2]))
                self.p.stdout.readline()
            elif parts[0] == b"ERROR":
                return ("error", line.decode(errors="replace").strip())
            elif parts[0] == b"DONE":
                if vector is not None:
                    return ("embedding", dim, vector, [p.decode() for p in parts])
                return ("text", text)

    def embed(self, rid, payload, pool=0, ids=0, slot=0):
        if isinstance(payload, str):
            payload = payload.encode()
        self.send(f"EMBED {rid} {slot} {len(payload)} {pool} {ids}\n".encode() + payload + b"\n")
        return self.answer()

    def vector(self, rid, payload, pool=0, ids=0):
        answer = self.embed(rid, payload, pool, ids)
        assert answer[0] == "embedding", answer
        return answer[2]

    def chat(self, rid, prompt, max_tokens=6):
        body = prompt.encode()
        self.send(f"SUBMIT {rid} 0 {len(body)} {max_tokens} 0 1\n".encode() + body + b"\n")
        answer = self.answer()
        assert answer[0] == "text", answer
        return answer[1]

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        self.p.wait(timeout=120)
        self.p.stdout.close()
        log = self.log()
        self.err.close()
        return log


def floats(raw):
    return struct.unpack(f"<{len(raw) // 4}f", raw)


@unittest.skipUnless(os.path.isfile(ENGINE) or REQUIRED,
                     f"{ENGINE} is not built (make -C c qwen36)")
class Qwen36EmbedServeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(ENGINE):
            raise AssertionError(f"{ENGINE} is not built (make -C c qwen36)")
        cls.dir = tempfile.mkdtemp(prefix="qwen36-embed-")
        cls.snap = os.path.join(cls.dir, "snap")
        os.mkdir(cls.snap)
        graph_fixture.write_fixture(cls.snap)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def engine(self, **env):
        # COLI_METAL=0: a METAL=1 build runs its graph on this fixture, which keeps no hidden states
        engine = Engine(self.snap, **dict({"COLI_METAL": "0"}, **env))
        self.addCleanup(engine.close)
        return engine

    def test_caps_say_the_size_and_a_vector_has_it(self):
        engine = self.engine()
        self.assertEqual(engine.caps.get("embed"), str(HIDDEN))
        kind, dim, raw, done = engine.embed("e1", "Hello")
        self.assertEqual((kind, dim, len(raw)), ("embedding", HIDDEN, 4 * HIDDEN))
        values = floats(raw)
        self.assertTrue(all(math.isfinite(v) for v in values))
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in values)), 1.0, places=5)
        # DONE <id> STAT <completion> <tok/s> <hit%> <rss> <prompt tokens> <length limited>
        self.assertEqual(done[:4], ["DONE", "e1", "STAT", "0"])
        self.assertEqual(done[7:9], ["5", "0"])

    def test_one_input_gives_one_vector_bit_for_bit(self):
        engine = self.engine()
        first = engine.vector("e1", "Hello")
        self.assertEqual(engine.vector("e2", "Hello"), first)
        other = engine.vector("e3", "World")
        self.assertNotEqual(other, first)
        self.assertEqual(engine.vector("e4", "Hello"), first)      # after another input
        # a second process, as a restarted server
        self.assertEqual(self.engine().vector("e1", "Hello"), first)

    def test_text_and_its_token_ids_agree(self):
        engine = self.engine()
        text = engine.vector("e1", "Hello")
        ids = " ".join(str(i) for i in ids_of("Hello"))
        self.assertEqual(engine.vector("e2", ids, ids=1), text)
        self.assertEqual(engine.vector("e3", ids.replace(" ", "\n") + "\n", ids=1), text)

    def test_the_mean_and_the_last_token_differ(self):
        engine = self.engine()
        mean = engine.vector("e1", "Hello", pool=0)
        last = engine.vector("e2", "Hello", pool=1)
        self.assertNotEqual(mean, last)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in floats(last))), 1.0, places=5)
        # one token: its own state is the mean and the last
        self.assertEqual(engine.vector("e3", "H", pool=0), engine.vector("e4", "H", pool=1))

    def test_a_conversation_and_embeddings_do_not_change_each_other(self):
        engine = self.engine()
        prompt = graph_fixture.chat(("user", "Hello"))
        reply = engine.chat("c1", prompt)
        vector = engine.vector("e1", "World")
        self.assertEqual(engine.chat("c2", prompt), reply)          # the slot starts the turn again
        self.assertEqual(engine.vector("e2", "World"), vector)      # and the state it left is not read
        fresh = self.engine()
        self.assertEqual(fresh.vector("e1", "World"), vector)
        self.assertEqual(fresh.chat("c1", prompt), reply)

    def test_refusals_leave_the_session_whole(self):
        engine = self.engine()
        for rid, payload, ids, word in (("x1", "", 0, "EMBED_INVALID"),
                                        ("x2", "1 2 999", 1, "EMBED_INVALID"),
                                        ("x3", "1 two 3", 1, "EMBED_INVALID"),
                                        ("x4", "", 1, "EMBED_INVALID"),
                                        ("x5", "-1", 1, "EMBED_INVALID")):
            with self.subTest(rid=rid):
                kind, line = engine.embed(rid, payload, ids=ids)
                self.assertEqual(kind, "error")
                self.assertTrue(line.startswith(f"ERROR {rid} {word}"), line)
        self.assertEqual(engine.embed("ok", "Hello")[0], "embedding")

    def test_a_cancel_ends_the_read_and_the_session_goes_on(self):
        # COLI_PROMPT_BREAK_AFTER=1: stdin is read from the request's second check on, so the
        # CANCEL written with the EMBED stops the read between two layers
        engine = self.engine(COLI_PROMPT_BREAK_AFTER="1")
        engine.send(b"EMBED x1 0 5 0 0\nHello\nCANCEL x1\n")
        kind, line = engine.answer()
        self.assertEqual((kind, line), ("error", "ERROR x1 CANCELLED"))
        self.assertEqual(engine.vector("e1", "Hello"), self.engine().vector("e1", "Hello"))

    def test_the_conversation_is_parked_and_comes_back(self):
        # a conversation of COLI_PARK_MIN tokens or more is kept apart while the embedding
        # runs, and its next turn continues it instead of reading it again
        long_turn = graph_fixture.chat(("user", "Hello " * 12))
        engine = self.engine(COLI_PARK_MIN="8", COLI_PREFIX_LOG="1")
        first = engine.chat("c1", long_turn)
        vector = engine.vector("e1", "Hi")
        again = engine.chat("c2", long_turn)
        log = engine.log()
        self.assertIn("conversation is back", log)
        self.assertEqual(again, first)
        plain = self.engine(COLI_PARK="0")
        self.assertEqual(plain.chat("c1", long_turn), first)
        self.assertEqual(plain.vector("e1", "Hi"), vector)
        self.assertEqual(plain.chat("c2", long_turn), first)

    def test_one_conversation_has_one_slot(self):
        engine = self.engine()
        kind, line = engine.embed("x1", "Hello", slot=3)
        self.assertEqual(kind, "error")
        self.assertIn("invalid cache slot", line)
        self.assertEqual(engine.embed("ok", "Hello")[0], "embedding")

    def test_an_input_longer_than_the_context(self):
        engine = self.engine(Q36_MAXT="16")
        kind, line = engine.embed("x1", "a" * 17)
        self.assertEqual(kind, "error")
        self.assertIn("CONTEXT_EXCEEDED prompt_tokens=17 requested=0 capacity=16", line)
        self.assertEqual(engine.embed("ok", "a" * 16)[0], "embedding")

    def test_a_header_that_does_not_parse_ends_the_session(self):
        # the payload's length is unknown, so nothing after it can be read as a frame
        engine = self.engine()
        engine.send(b"EMBED b1 0 5 9 0\nHello\n")
        kind, line = engine.answer()
        self.assertEqual(kind, "error")
        self.assertTrue(line.startswith("ERROR b1 EMBED_INVALID"), line)
        engine.p.wait(timeout=120)

    def test_two_conversations_at_once(self):
        engine = self.engine(KV_SLOTS="2")
        self.assertEqual(engine.caps.get("embed"), str(HIDDEN))
        one = engine.embed("e1", "Hello", slot=0)
        two = engine.embed("e2", "Hello", slot=1)
        self.assertEqual((one[0], two[0]), ("embedding", "embedding"))
        self.assertEqual(one[2], two[2])
        self.assertEqual(self.engine().vector("e1", "Hello"), one[2])
        kind, line = engine.embed("e3", "Hello", slot=2)
        self.assertEqual(kind, "error")
        self.assertIn("invalid cache slot", line)

    def graph(self, **env):
        """The engine with its Metal graph, or a skip where the build has none."""
        engine = Engine(self.snap, **env)          # no COLI_METAL=0
        self.addCleanup(engine.close)
        if "[qwen36-metal] graph ready" not in engine.log():
            self.assertEqual(engine.caps.get("embed"), str(HIDDEN))
            self.skipTest("the Metal graph does not run here: the CPU engine answers")
        return engine

    def test_the_metal_graph_embeds(self):
        engine = self.graph()
        self.assertEqual(engine.caps.get("embed"), str(HIDDEN))
        kind, dim, raw, done = engine.embed("g1", "Hello")
        self.assertEqual((kind, dim, len(raw)), ("embedding", HIDDEN, 4 * HIDDEN))
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in floats(raw))), 1.0, places=5)
        self.assertEqual(done[7:9], ["5", "0"])
        self.assertEqual(engine.vector("g2", "Hello"), raw)
        self.assertNotEqual(engine.vector("g3", "World"), raw)
        self.assertEqual(engine.vector("g4", "Hello"), raw)
        self.assertNotEqual(engine.vector("g5", "Hello", pool=1), raw)
        self.assertEqual(self.graph().vector("g1", "Hello"), raw)      # a second process

    def assert_close(self, a, b, tolerance=2e-4):
        """Two unit vectors within the tolerance test_qwen36_graph holds the exact graph
        and the CPU engine to (its logits: 2e-4)."""
        worst = max(abs(x - y) for x, y in zip(floats(a), floats(b)))
        self.assertLess(worst, tolerance)
        self.assertEqual(len(a), len(b))

    def test_the_metal_graph_in_exact_mode_gives_the_cpu_engines_vector(self):
        # exact mode sums as the CPU engine does (docs/qwen36-metal.md), in the arithmetic
        # test_qwen36_graph's CPU reference runs with
        cpu = self.engine(**graph_fixture.CPU)
        graph = self.graph(QWEN36_METAL_EXACT="1")
        for text, pool in (("Hello", 0), ("Hello", 1), ("H", 0), ("Hello World " * 3, 0)):
            with self.subTest(text=text, pool=pool):
                payload = text.replace(" ", "")
                self.assert_close(graph.vector("g", payload, pool=pool), cpu.vector("c", payload, pool=pool))

    def test_the_metal_graph_over_several_batches(self):
        # an input longer than a prompt batch: every batch's rows are in the mean
        text = "HelloWorld" * 5
        whole = self.graph(QWEN36_METAL_EXACT="1").vector("g", text)
        pieces = self.graph(QWEN36_METAL_EXACT="1", QWEN36_PROMPT_ROWS="16").vector("g", text)
        self.assertEqual(pieces, whole)
        self.assert_close(whole, self.engine(**graph_fixture.CPU).vector("c", text))

    def test_the_metal_graph_keeps_a_conversation_right_after_an_embedding(self):
        # the graph's copy of an earlier prompt counts on KV rows the embedding writes over:
        # the turn after it must read the conversation again and answer the same
        prompt = graph_fixture.chat(("user", "Hello"))
        engine = self.graph()
        reply = engine.chat("c1", prompt)
        vector = engine.vector("e1", "World")
        self.assertEqual(engine.chat("c2", prompt), reply)
        self.assertEqual(engine.vector("e2", "World"), vector)
        self.assertEqual(engine.chat("c3", prompt), reply)
        fresh = self.graph()
        self.assertEqual(fresh.vector("e1", "World"), vector)
        self.assertEqual(fresh.chat("c1", prompt), reply)


if __name__ == "__main__":
    unittest.main()
