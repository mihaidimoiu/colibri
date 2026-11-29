"""POST /v1/embeddings: the EMBED command, end to end.

A vector is the served chat model's own final hidden state, pooled over the
input and L2-normalised by the engine. An engine that answers says so with
`embed=<dim>` in its CAPS line; the gateway never sends EMBED to one that did
not. Three layers are pinned here:

  EmbedProtocol       the wire, against a fake engine process: the EMBED frame
                      byte for byte for a text and for token ids, the EMBEDDING
                      + DONE reply, the refusals as the caller's 400, the CAPS
                      value.
  EmbeddingsGateway   the HTTP route against a fake engine: the OpenAI shape,
                      every form of `input`, base64, `dimensions`, the usage sum,
                      /v1/models, and the answer for an engine without the path.
  Qwen36EndToEnd      the real qwen36 on the fixture test_qwen36_graph writes,
                      behind the real gateway: the same request twice gives the
                      same vectors, and a chat turn still answers afterwards.
                      Skipped without c/qwen36 (QWEN36_EMBED_REQUIRED=1, which
                      `make qwen36-embed-serve-check` sets, turns the skip into a
                      failure).
"""
import base64
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import openai_server  # noqa: E402
from family_registry import FAMILIES, family_by_id, public_metadata  # noqa: E402
from openai_server import APIError, APIServer, Engine, READY  # noqa: E402
from test_openai_server import BlockingStream, FakeProcess  # noqa: E402

QWEN36 = Path(os.environ.get("QWEN36_EMBED_ENGINE")
              or HERE / ("qwen36.exe" if os.name == "nt" else "qwen36"))
REQUIRED = os.environ.get("QWEN36_EMBED_REQUIRED") == "1"
DIM = 4


def packed(values):
    return struct.pack(f"<{len(values)}f", *values)


def embed_process(on_frame, caps=b"CAPS vision=0 embed=4\n"):
    """A FakeProcess whose handshake announces an engine that embeds."""
    process = FakeProcess(on_frame)
    process.stdout = BlockingStream(READY + caps + b"STAT 0 0.0 0.0 1.00 0 0\n")
    return process


class EmbedProtocol(unittest.TestCase):
    def start(self, respond, caps=b"CAPS vision=0 embed=4\n"):
        process = embed_process(respond, caps)
        with patch("openai_server.subprocess.Popen", return_value=process):
            engine = Engine("qwen36", "model", family=family_by_id("qwen36"))
        self.addCleanup(engine.close)
        return engine, process

    def test_caps_say_the_size(self):
        engine, _ = self.start(lambda process, frame: None)
        self.assertEqual(engine.embed_dim, 4)
        self.assertTrue(openai_server.engine_embeds(engine))
        self.assertTrue(engine.chats)

    def test_an_engine_that_says_nothing_does_not_embed(self):
        for caps in (b"CAPS vision=0\n", b"", b"CAPS vision=0 embed=0\n", b"CAPS embed=many\n",
                     b"CAPS embed=-4\n", b"CAPS embed=99999999\n"):
            with self.subTest(caps=caps):
                engine, process = self.start(lambda process, frame: self.fail("written"), caps)
                self.assertEqual(engine.embed_dim, 0)
                self.assertFalse(openai_server.engine_embeds(engine))
                with self.assertRaises(APIError) as caught:
                    engine.embed("hello")
                self.assertEqual((caught.exception.status, caught.exception.code),
                                 (400, "unsupported_endpoint"))
                self.assertEqual(process.writes, [])      # EMBED never reaches it

    def test_round_trip_is_byte_exact(self):
        vector = packed([0.5, -0.5, 0.5, 0.5])
        text = "sé"
        expected = f"EMBED 1 0 {len(text.encode())} 0 0\n".encode() + text.encode() + b"\n"

        def respond(process, frame):
            self.assertEqual(frame, expected)
            process.stdout.feed(b"EMBEDDING 1 4 16\n" + vector + b"\nDONE 1 STAT 0 250.000 0.0 1.00 3 0\n")

        engine, process = self.start(respond)
        raw, stats = engine.embed(text)
        self.assertEqual(process.writes, [expected])
        self.assertEqual(raw, vector)
        self.assertEqual((stats["prompt_tokens"], stats["completion_tokens"]), (3, 0))

    def test_token_ids_and_the_last_token(self):
        frames = []

        def respond(process, frame):
            frames.append(frame)
            process.stdout.feed(b"EMBEDDING 1 4 16\n" + packed([1, 0, 0, 0]) +
                                b"\nDONE 1 STAT 0 1.000 0.0 1.00 3 0\n")

        engine, _ = self.start(respond)
        engine.embed([5, 17, 3], "last")
        self.assertEqual(frames, [b"EMBED 1 0 6 1 1\n5 17 3\n"])

    def test_a_vector_with_a_newline_byte_in_it(self):
        vector = b"\n\n\n\n" * 4      # float32 values whose bytes are newlines

        def respond(process, frame):
            process.stdout.feed(b"EMBEDDING 1 4 16\n" + vector + b"\nDONE 1 STAT 0 1.000 0.0 1.00 1 0\n")

        engine, _ = self.start(respond)
        self.assertEqual(engine.embed("x")[0], vector)

    def test_refusals_are_the_callers(self):
        for line, status, code, param in (
                (b"ERROR 1 EMBED_INVALID the input has no tokens\n", 400, "invalid_value", "input"),
                (b"ERROR 1 EMBED_UNSUPPORTED this engine did not announce embed in CAPS\n",
                 400, "unsupported_endpoint", "model"),
                (b"ERROR 1 CONTEXT_EXCEEDED prompt_tokens=17 requested=0 capacity=16\n",
                 400, "context_length_exceeded", "messages")):
            with self.subTest(line=line):
                engine, _ = self.start(lambda process, frame, line=line: process.stdout.feed(line))
                with self.assertRaises(APIError) as caught:
                    engine.embed("x")
                error = caught.exception
                self.assertEqual((error.status, error.code, error.param), (status, code, param))

    def test_an_engine_failure_is_not_the_callers(self):
        engine, _ = self.start(lambda process, frame:
                               process.stdout.feed(b"ERROR 1 EMBED_FAILED out of memory\n"))
        with self.assertRaises(RuntimeError):
            engine.embed("x")

    def test_done_without_a_vector_and_a_vector_of_another_size(self):
        engine, _ = self.start(lambda process, frame:
                               process.stdout.feed(b"DONE 1 STAT 0 1.000 0.0 1.00 1 0\n"))
        with self.assertRaisesRegex(RuntimeError, "without an EMBEDDING"):
            engine.embed("x")
        engine, _ = self.start(lambda process, frame: process.stdout.feed(
            b"EMBEDDING 1 2 8\n" + packed([1, 0]) + b"\nDONE 1 STAT 0 1.000 0.0 1.00 1 0\n"))
        with self.assertRaisesRegex(RuntimeError, "after announcing embed=4"):
            engine.embed("x")

    def test_a_frame_whose_size_is_not_four_bytes_a_value_stops_the_dispatcher(self):
        engine, _ = self.start(lambda process, frame: process.stdout.feed(b"EMBEDDING 1 4 15\n"))
        with self.assertRaises(RuntimeError):
            engine.embed("x")


class FakeEmbedEngine:
    """An engine that embeds from a rule: a unit vector whose first value says how many
    tokens the input had (a string: its characters; ids: their count)."""

    decides = False
    chats = True
    kv_slots = 2
    vision = False

    def __init__(self, dim=DIM, refuse_at=None, too_long=None):
        self.embed_dim = dim
        self.calls = []
        self.refuse_at = refuse_at
        self.too_long = too_long

    def embed(self, item, pooling="mean", cache_slot=0, cancelled=None):
        self.calls.append((item, pooling, cache_slot))
        tokens = len(item)
        if self.refuse_at is not None and len(self.calls) - 1 == self.refuse_at:
            raise APIError(400, "`input`: token ids are whole numbers from 0 to 127.", "input",
                           "invalid_value")
        if self.too_long is not None and tokens > self.too_long:
            error = APIError(400, "too long", "messages", "context_length_exceeded")
            error.context = (tokens, self.too_long)
            raise error
        first = 1.0 / (1 + tokens)
        rest = math.sqrt((1.0 - first * first) / (self.embed_dim - 1))
        return packed([first] + [rest] * (self.embed_dim - 1)), {"prompt_tokens": tokens}

    def generate(self, *args, **kwargs):
        raise AssertionError("an embedding request never generates")

    def close(self):
        pass


class NoEmbedEngine:
    decides = False
    chats = True
    kv_slots = 1
    vision = False

    def embed(self, *args, **kwargs):
        raise AssertionError("EMBED is never sent to an engine that did not announce it")

    def close(self):
        pass


class Gateway(unittest.TestCase):
    ARCH = "qwen36"

    def serve(self, engine):
        arch = patch.object(openai_server, "ARCH", self.ARCH)
        arch.start()
        self.addCleanup(arch.stop)
        self.engine = engine
        self.server = APIServer(("127.0.0.1", 0), engine, "qwen36-test",
                                kv_slots=getattr(engine, "kv_slots", 1))
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def get(self, path):
        with urlopen(self.base + path, timeout=30) as response:
            return json.loads(response.read())

    def post(self, path, body, timeout=120):
        body = dict({"model": "qwen36-test"}, **body)     # the served model, unless the test names one
        request = Request(self.base + path, data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read()), dict(response.headers)

    def post_error(self, path, body):
        try:
            self.post(path, body)
        except HTTPError as error:
            return error.code, json.loads(error.read())["error"]
        self.fail("the request was accepted")


class EmbeddingsGateway(Gateway):
    def test_an_engine_that_went_is_answered_by_the_one_started_again(self):
        # keep_engine replaces a dead engine; the request used to keep the dead one (a 500)
        fresh = FakeEmbedEngine()
        test = self

        class Dying(FakeEmbedEngine):
            alive = True

            def embed(self, item, pooling="mean", cache_slot=0, cancelled=None):
                self.calls.append((item, pooling, cache_slot))
                self.alive = False
                test.server.engine = fresh
                raise RuntimeError("colibri engine exited unexpectedly (-11)")

        dying = Dying()
        self.serve(dying)
        reply, _ = self.post("/v1/embeddings", {"input": ["ab", "abcd"]})
        self.assertEqual([len(item["embedding"]) for item in reply["data"]], [DIM, DIM])
        self.assertEqual(len(dying.calls), 1)
        self.assertEqual([call[0] for call in fresh.calls], ["ab", "abcd"])

    def test_an_engine_that_went_and_did_not_come_back_is_a_server_error(self):
        class Gone(FakeEmbedEngine):
            alive = False

            def embed(self, item, pooling="mean", cache_slot=0, cancelled=None):
                raise RuntimeError("colibri engine exited unexpectedly (-11)")

        self.serve(Gone())
        with patch.object(APIServer, "ENGINE_RETRY_WAIT_S", 0.3):
            status, error = self.post_error("/v1/embeddings", {"input": "ab"})
        self.assertEqual(status, 500)

    def test_an_instruction_is_written_before_each_text(self):
        self.serve(FakeEmbedEngine())
        reply, _ = self.post("/v1/embeddings", {"input": ["cats", "dogs"],
                                                "colibri": {"instruction": " Find pets "}})
        self.assertEqual([call[0] for call in self.engine.calls],
                         ["Instruct: Find pets\nQuery: cats", "Instruct: Find pets\nQuery: dogs"])
        self.assertEqual(reply["colibri"]["instruction"], "Find pets")
        for options in ({"instruction": ""}, {"instruction": 3}, {"instruction": "  "}):
            with self.subTest(options=options):
                status, error = self.post_error("/v1/embeddings", {"input": "a", "colibri": options})
                self.assertEqual((status, error["param"]), (400, "colibri.instruction"))
        status, error = self.post_error("/v1/embeddings",
                                        {"input": [1, 2], "colibri": {"instruction": "x"}})
        self.assertEqual((status, error["param"]), (400, "colibri.instruction"))

    def test_a_value_that_is_not_a_number_is_not_sent_as_json(self):
        class Broken(FakeEmbedEngine):
            def embed(self, item, pooling="mean", cache_slot=0, cancelled=None):
                return packed([float("nan")] + [0.0] * (self.embed_dim - 1)), {"prompt_tokens": 1}

        self.serve(Broken())
        for encoding in ("float", "base64"):
            with self.subTest(encoding=encoding):
                status, error = self.post_error("/v1/embeddings",
                                                {"input": "a", "encoding_format": encoding})
                self.assertEqual(status, 500)

    def test_the_openai_shape(self):
        self.serve(FakeEmbedEngine())
        reply, headers = self.post("/v1/embeddings", {"model": "qwen36-test", "input": "hello"})
        self.assertEqual(reply["object"], "list")
        self.assertEqual(reply["model"], "qwen36-test")
        self.assertEqual(len(reply["data"]), 1)
        item = reply["data"][0]
        self.assertEqual((item["object"], item["index"], len(item["embedding"])), ("embedding", 0, DIM))
        self.assertAlmostEqual(item["embedding"][0], 1 / 6, places=6)
        self.assertAlmostEqual(math.fsum(v * v for v in item["embedding"]), 1.0, places=6)
        self.assertEqual(reply["usage"], {"prompt_tokens": 5, "total_tokens": 5})
        self.assertEqual(reply["colibri"]["pooling"], "mean")
        self.assertEqual(reply["colibri"]["dimensions"], DIM)
        self.assertTrue(reply["colibri"]["normalized"])
        self.assertIn("x-colibri-queue-wait-ms", {k.lower() for k in headers})
        self.assertEqual(self.engine.calls, [("hello", "mean", 0)])

    def test_every_form_of_input(self):
        self.serve(FakeEmbedEngine())
        for given, items in (("hi", ["hi"]),
                             (["a", "bcd"], ["a", "bcd"]),
                             ([5, 6, 7], [[5, 6, 7]]),
                             ([[5], [6, 7]], [[5], [6, 7]])):
            with self.subTest(input=given):
                self.engine.calls.clear()
                reply, _ = self.post("/v1/embeddings", {"input": given})
                self.assertEqual([call[0] for call in self.engine.calls], items)
                self.assertEqual([d["index"] for d in reply["data"]], list(range(len(items))))
                tokens = sum(len(item) for item in items)
                self.assertEqual(reply["usage"], {"prompt_tokens": tokens, "total_tokens": tokens})

    def test_one_admission_holds_one_slot_for_the_whole_request(self):
        self.serve(FakeEmbedEngine())
        self.post("/v1/embeddings", {"input": ["a", "b", "c"], "cache_slot": 1})
        self.assertEqual([call[2] for call in self.engine.calls], [1, 1, 1])

    def test_base64_is_the_engines_bytes(self):
        self.serve(FakeEmbedEngine())
        as_floats, _ = self.post("/v1/embeddings", {"input": "hello"})
        as_text, _ = self.post("/v1/embeddings", {"input": "hello", "encoding_format": "base64"})
        raw = base64.b64decode(as_text["data"][0]["embedding"])
        self.assertEqual(len(raw), 4 * DIM)
        self.assertEqual(list(struct.unpack(f"<{DIM}f", raw)), as_floats["data"][0]["embedding"])

    def test_pooling(self):
        self.serve(FakeEmbedEngine())
        reply, _ = self.post("/v1/embeddings", {"input": "hello", "colibri": {"pooling": "last"}})
        self.assertEqual(reply["colibri"]["pooling"], "last")
        self.assertEqual(self.engine.calls[-1][1], "last")

    def test_what_is_refused_before_the_engine_is_asked(self):
        self.serve(FakeEmbedEngine())
        for body, param in (({}, "input"),
                            ({"input": ""}, "input"),
                            ({"input": []}, "input"),
                            ({"input": ["a", ""]}, "input"),
                            ({"input": ["a", 5]}, "input"),
                            ({"input": [[]]}, "input"),
                            ({"input": [[1, -2]]}, "input"),
                            ({"input": [1.5]}, "input"),
                            ({"input": [True]}, "input"),
                            ({"input": {"text": "a"}}, "input"),
                            ({"input": "a\0b"}, "input"),
                            ({"input": ["a"] * 65}, "input"),
                            ({"input": "a", "encoding_format": "hex"}, "encoding_format"),
                            ({"input": "a", "dimensions": 2}, "dimensions"),
                            ({"input": "a", "dimensions": "4"}, "dimensions"),
                            ({"input": "a", "colibri": {"pooling": "max"}}, "colibri.pooling"),
                            ({"input": "a", "colibri": "mean"}, "colibri"),
                            ({"input": "a", "cache_slot": 2}, "cache_slot"),
                            ({"input": "a", "cache_slot": True}, "cache_slot")):
            with self.subTest(body=str(body)[:60]):
                status, error = self.post_error("/v1/embeddings", body)
                self.assertEqual((status, error["param"]), (400, param), error)
        self.assertEqual(self.engine.calls, [])
        # the size the model has is accepted, and 64 inputs are
        self.post("/v1/embeddings", {"input": "a", "dimensions": DIM})
        self.assertEqual(len(self.post("/v1/embeddings", {"input": ["a"] * 64})[0]["data"]), 64)

    def test_an_input_the_engine_refuses_is_named_by_its_index(self):
        self.serve(FakeEmbedEngine(refuse_at=1))
        status, error = self.post_error("/v1/embeddings", {"input": [[1], [999], [2]]})
        self.assertEqual((status, error["param"], error["code"]), (400, "input", "invalid_value"))
        self.assertIn("`input[1]`", error["message"])
        self.assertEqual(len(self.engine.calls), 2)      # the third was never sent

    def test_an_input_longer_than_the_context(self):
        self.serve(FakeEmbedEngine(too_long=8))
        status, error = self.post_error("/v1/embeddings", {"input": ["short", "x" * 9]})
        self.assertEqual((status, error["param"], error["code"]),
                         (400, "input", "context_length_exceeded"))
        self.assertIn("`input[1]` is 9 tokens", error["message"])
        self.assertIn("holds 8", error["message"])

    def test_models_say_it(self):
        self.serve(FakeEmbedEngine())
        entry = self.get("/v1/models")["data"][0]
        self.assertIn("embeddings", entry["capabilities"])
        self.assertEqual(entry["embedding_dimensions"], DIM)

    def test_the_model_name_is_checked_as_on_the_other_routes(self):
        self.serve(FakeEmbedEngine())
        status, error = self.post_error("/v1/embeddings", {"model": "another", "input": "a"})
        self.assertEqual(status, 404, error)


class NoEmbeddings(Gateway):
    def test_a_family_with_the_path_whose_engine_did_not_announce_it(self):
        self.serve(NoEmbedEngine())
        status, error = self.post_error("/v1/embeddings", {"input": "hello"})
        self.assertEqual((status, error["code"], error["param"]), (400, "unsupported_endpoint", "model"))
        self.assertIn("COLI_METAL=0", error["message"])
        entry = self.get("/v1/models")["data"][0]
        self.assertNotIn("embeddings", entry["capabilities"])
        self.assertNotIn("embedding_dimensions", entry)

    def test_a_family_without_the_path(self):
        self.ARCH = "olmoe"
        self.serve(NoEmbedEngine())
        status, error = self.post_error("/v1/embeddings", {"input": "hello"})
        self.assertEqual((status, error["code"]), (400, "unsupported_endpoint"))
        self.assertIn("no embedding path", error["message"])
        self.assertNotIn("COLI_METAL", error["message"])


class RegistryFlag(unittest.TestCase):
    def test_the_families_whose_engine_reads_embed(self):
        """The flag follows the engines: a family has it when its engine's source
        reads the EMBED command."""
        for family in FAMILIES:
            with self.subTest(family=family.id):
                source = HERE / f"{family.engine_artifact}.c"
                reads = source.is_file() and "COLI_SERVE_COMMAND_EMBED" in source.read_text(
                    encoding="utf-8", errors="replace")
                self.assertEqual(family.capabilities.embeddings, reads)
                self.assertIs(public_metadata(family)["capabilities"]["embeddings"],
                              family.capabilities.embeddings)
        self.assertTrue(family_by_id("qwen36").capabilities.embeddings)


@unittest.skipUnless(QWEN36.is_file() or REQUIRED, f"{QWEN36} is not built (make -C c qwen36)")
class Qwen36EndToEnd(Gateway):
    """The real engine on the fixture test_qwen36_graph writes, behind the real gateway."""

    @classmethod
    def setUpClass(cls):
        if not QWEN36.is_file():
            raise AssertionError(f"{QWEN36} is not built (make -C c qwen36)")
        import test_qwen36_graph as graph_fixture
        cls.hidden = graph_fixture.HIDDEN
        cls.dir = tempfile.mkdtemp(prefix="qwen36-embed-api-")
        cls.snap = os.path.join(cls.dir, "snap")
        os.mkdir(cls.snap)
        graph_fixture.write_fixture(cls.snap)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def start(self, **env):
        engine = Engine(QWEN36, self.snap, family=family_by_id("qwen36"),
                        env=dict(os.environ, SNAP=self.snap, TOK=os.path.join(self.snap, "tokenizer.json"),
                                 Q36_MAXT="4096", OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", **env))
        self.addCleanup(engine.close)
        self.serve(engine)
        return engine

    def test_vectors_over_http(self):
        engine = self.start(COLI_METAL="0")
        self.assertEqual(engine.embed_dim, self.hidden)
        entry = self.get("/v1/models")["data"][0]
        self.assertEqual(entry["embedding_dimensions"], self.hidden)
        body = {"input": ["Hello", "World", "Hello"]}
        first, _ = self.post("/v1/embeddings", body)
        vectors = [d["embedding"] for d in first["data"]]
        self.assertEqual([len(v) for v in vectors], [self.hidden] * 3)
        for vector in vectors:
            self.assertAlmostEqual(math.sqrt(math.fsum(v * v for v in vector)), 1.0, places=5)
        self.assertEqual(vectors[0], vectors[2])          # one input, one vector
        self.assertNotEqual(vectors[0], vectors[1])
        self.assertEqual(first["usage"], {"prompt_tokens": 15, "total_tokens": 15})
        # a chat turn in between, then the same request: the same vectors
        chat, _ = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hello"}],
                                                     "max_tokens": 4, "temperature": 0})
        self.assertEqual(chat["choices"][0]["message"]["role"], "assistant")
        again, _ = self.post("/v1/embeddings", body)
        self.assertEqual([d["embedding"] for d in again["data"]], vectors)
        # token ids and base64: the same bytes
        ids = [ord(ch) - 33 for ch in "Hello"]
        raw = base64.b64decode(self.post("/v1/embeddings", {"input": ids, "encoding_format": "base64"})[0]
                               ["data"][0]["embedding"])
        self.assertEqual(list(struct.unpack(f"<{self.hidden}f", raw)), vectors[0])
        last, _ = self.post("/v1/embeddings", {"input": "Hello", "colibri": {"pooling": "last"}})
        self.assertNotEqual(last["data"][0]["embedding"], vectors[0])

    def test_what_the_engine_refuses(self):
        self.start(COLI_METAL="0")
        status, error = self.post_error("/v1/embeddings", {"input": [[1, 2], [5000]]})
        self.assertEqual((status, error["param"], error["code"]), (400, "input", "invalid_value"))
        self.assertIn("`input[1]`", error["message"])
        self.assertEqual(len(self.post("/v1/embeddings", {"input": "Hello"})[0]["data"]), 1)

    def test_under_the_metal_graph(self):
        # the engine as it starts with nothing set: a Metal build runs its graph, which
        # announces embeddings too and answers the route
        engine = self.start()
        self.assertEqual(engine.embed_dim, self.hidden)
        reply, _ = self.post("/v1/embeddings", {"input": ["Hello", "World"]})
        again, _ = self.post("/v1/embeddings", {"input": ["Hello", "World"]})
        self.assertEqual([item["embedding"] for item in reply["data"]],
                         [item["embedding"] for item in again["data"]])
        self.assertEqual(len(reply["data"][0]["embedding"]), self.hidden)
        self.assertEqual(self.get("/v1/models")["data"][0]["embedding_dimensions"], self.hidden)


if __name__ == "__main__":
    unittest.main()
