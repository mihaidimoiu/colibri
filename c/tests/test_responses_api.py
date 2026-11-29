"""POST /v1/responses: OpenAI's Responses request answered through the chat path.

Stateless: the request is rewritten as a chat completion (responses_to_chat), runs as
one, and the reply is rewritten as a response object (chat_to_response). These tests
hold the translation both ways and the route against a fake engine: what a client
written for the Responses API reads (`output`, `output_text`, `status`, `usage`) and
what this server refuses by name (stored responses, tools that are not functions),
and the event sequence of a stream.
"""
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from openai_server import APIError, APIServer, chat_to_response, responses_to_chat
from tests.test_anthropic_messages import FakeEngine as ScriptedEngine


class FakeEngine(ScriptedEngine):
    """The scripted engine, with the ACCEPT a real engine sends before its text: the chat
    stream opens on it, and text sent before it opens is not streamed."""

    def generate(self, *args, on_accept=None, **kwargs):
        if on_accept is not None:
            on_accept({"prompt_tokens": 11})
        return super().generate(*args, **kwargs)


class Translation(unittest.TestCase):
    def test_a_string_and_instructions(self):
        chat = responses_to_chat({"model": "m", "input": "Hi", "instructions": "Be brief.",
                                  "max_output_tokens": 7, "temperature": 0.2})
        self.assertEqual(chat["messages"], [{"role": "system", "content": "Be brief."},
                                            {"role": "user", "content": "Hi"}])
        self.assertEqual((chat["max_tokens"], chat["temperature"], chat["model"]), (7, 0.2, "m"))

    def test_items_with_a_tool_round_trip(self):
        chat = responses_to_chat({"input": [
            {"role": "developer", "content": "rules"},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Rome\"}"},
            {"type": "function_call", "call_id": "c2", "name": "get_time", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "18C"},
            {"type": "function_call_output", "call_id": "c2", "output": {"h": 9}},
            {"role": "assistant", "content": [{"type": "output_text", "text": "18C at nine."}]},
        ]})
        roles = [m["role"] for m in chat["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "tool", "assistant"])
        calls = chat["messages"][2]["tool_calls"]
        self.assertEqual([c["id"] for c in calls], ["c1", "c2"])
        self.assertEqual(calls[0]["function"], {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"})
        self.assertEqual(chat["messages"][3], {"role": "tool", "tool_call_id": "c1", "content": "18C"})
        self.assertEqual(json.loads(chat["messages"][4]["content"]), {"h": 9})
        self.assertEqual(chat["messages"][5]["content"], "18C at nine.")

    def test_tools_choice_format_and_effort(self):
        chat = responses_to_chat({
            "input": "x",
            "tools": [{"type": "function", "name": "f", "description": "d",
                       "parameters": {"type": "object"}, "strict": True}],
            "tool_choice": {"type": "function", "name": "f"},
            "text": {"format": {"type": "json_schema", "name": "out", "schema": {"type": "object"}}},
            "reasoning": {"effort": "low"}})
        self.assertEqual(chat["tools"], [{"type": "function", "function": {
            "name": "f", "description": "d", "parameters": {"type": "object"}, "strict": True}}])
        self.assertEqual(chat["tool_choice"], {"type": "function", "function": {"name": "f"}})
        self.assertEqual(chat["response_format"], {"type": "json_schema", "json_schema": {
            "name": "out", "schema": {"type": "object"}}})
        self.assertEqual(chat["reasoning_effort"], "low")

    def test_an_image_part_keeps_the_parts(self):
        chat = responses_to_chat({"input": [{"role": "user", "content": [
            {"type": "input_text", "text": "what is this"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}]})
        self.assertEqual(chat["messages"][0]["content"], [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])

    def test_what_is_refused_says_which(self):
        cases = (({"input": "x", "previous_response_id": "resp_1"}, "previous_response_id"),
                 ({"input": "x", "stream": "yes"}, "stream"),
                 ({"input": "x", "background": True}, "background"),
                 ({"input": []}, "input"), ({}, "input"), ({"input": 3}, "input"),
                 ({"input": [{"type": "computer_call"}]}, "input"),
                 ({"input": [{"role": "robot", "content": "x"}]}, "input"),
                 ({"input": [{"role": "user", "content": [{"type": "input_file"}]}]}, "input[0]"),
                 ({"input": "x", "tools": [{"type": "web_search"}]}, "tools"),
                 ({"input": "x", "text": {"format": {"type": "xml"}}}, "text.format"),
                 ({"input": "x", "instructions": 3}, "instructions"))
        for body, param in cases:
            with self.subTest(param=param, body=body):
                with self.assertRaises(APIError) as caught:
                    responses_to_chat(body)
                self.assertEqual((caught.exception.status, caught.exception.param), (400, param))
        # store: false and stream: false are what a stateless client sends
        responses_to_chat({"input": "x", "store": False, "stream": False, "previous_response_id": None})

    def test_the_reply_as_a_response(self):
        reply = {"id": "chatcmpl-abc", "created": 5, "model": "m", "choices": [{
            "index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "Looking.", "reasoning_content": "hm",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "f", "arguments": "{}"}}]}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}
        answer = chat_to_response(reply, {"input": "x", "instructions": "i"})
        self.assertEqual((answer["id"], answer["object"], answer["status"], answer["created_at"]),
                         ("resp_abc", "response", "completed", 5))
        self.assertEqual([item["type"] for item in answer["output"]],
                         ["reasoning", "message", "function_call"])
        self.assertEqual(answer["output"][1]["content"],
                         [{"type": "output_text", "text": "Looking.", "annotations": []}])
        self.assertEqual({k: answer["output"][2][k] for k in ("call_id", "name", "arguments")},
                         {"call_id": "c1", "name": "f", "arguments": "{}"})
        self.assertEqual(answer["output_text"], "Looking.")
        self.assertEqual(answer["usage"], {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6})
        self.assertEqual((answer["store"], answer["instructions"]), (False, "i"))

    def test_a_reply_cut_at_the_limit_is_incomplete(self):
        reply = {"id": "chatcmpl-z", "created": 1, "model": "m", "choices": [{
            "index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "ab"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}
        answer = chat_to_response(reply, {"input": "x", "max_output_tokens": 2})
        self.assertEqual(answer["status"], "incomplete")
        self.assertEqual(answer["incomplete_details"], {"reason": "max_output_tokens"})


class StreamRewrite(unittest.TestCase):
    """ResponsesStream on the chunks the chat path writes, without a server."""

    def rewrite(self, deltas, finish="stop", body=None):
        import io
        from openai_server import ResponsesStream
        raw = io.BytesIO()
        stream = ResponsesStream(raw, body or {"input": "x"})
        head = {"id": "chatcmpl-abc", "created": 5, "model": "m"}

        def send(choices, usage=None):
            stream.write(("data: " + json.dumps(dict(head, choices=choices, usage=usage)) + "\n\n").encode())

        stream.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        send([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        stream.write(b": keepalive\n\n")
        for delta in deltas:
            send([{"index": 0, "delta": delta, "finish_reason": None}])
        send([{"index": 0, "delta": {}, "finish_reason": finish}])
        send([], {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6})
        stream.write(b"data: [DONE]\n\n")
        text = raw.getvalue().decode()
        self.assertTrue(text.startswith("HTTP/1.1 200 OK\r\n"))       # the headers as written
        self.assertIn(": keepalive\n\n", text)
        self.assertNotIn("[DONE]", text)
        body_text = text.split("\r\n\r\n", 1)[1]
        return [json.loads(block.split("\n")[1][6:]) for block in body_text.split("\n\n")
                if block.startswith("event: ")]

    def test_reasoning_then_text_then_two_calls(self):
        events = self.rewrite([
            {"reasoning_content": "hm"}, {"reasoning_content": "m"},
            {"content": "Look"}, {"content": "ing."},
            {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                             "function": {"name": "f", "arguments": "{\"a\":"}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
            {"tool_calls": [{"index": 1, "id": "c2", "type": "function",
                             "function": {"name": "g", "arguments": "{}"}}]}], finish="tool_calls")
        added = [e["item"]["type"] for e in events if e["type"] == "response.output_item.added"]
        self.assertEqual(added, ["reasoning", "message", "function_call", "function_call"])
        done = [e for e in events if e["type"] == "response.output_item.done"]
        self.assertEqual([e["output_index"] for e in done], [0, 1, 2, 3])
        self.assertEqual(done[0]["item"]["summary"], [{"type": "summary_text", "text": "hmm"}])
        self.assertEqual(done[1]["item"]["content"][0]["text"], "Looking.")
        self.assertEqual({k: done[2]["item"][k] for k in ("call_id", "name", "arguments", "status")},
                         {"call_id": "c1", "name": "f", "arguments": "{\"a\":1}", "status": "completed"})
        # an item is closed before the next one opens
        kinds = [e["type"] for e in events]
        self.assertLess(kinds.index("response.reasoning_summary_text.done"),
                        kinds.index("response.content_part.added"))
        arguments = [e["arguments"] for e in events if e["type"] == "response.function_call_arguments.done"]
        self.assertEqual(arguments, ["{\"a\":1}", "{}"])
        last = events[-1]
        self.assertEqual(last["type"], "response.completed")
        self.assertEqual(last["response"]["output"], [e["item"] for e in done])
        self.assertEqual(last["response"]["usage"], {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6})
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))

    def test_an_answer_with_no_text_still_completes(self):
        events = self.rewrite([])
        self.assertEqual([e["type"] for e in events],
                         ["response.created", "response.in_progress", "response.completed"])
        self.assertEqual(events[-1]["response"]["output"], [])

    def test_a_json_error_passes_through(self):
        import io
        from openai_server import ResponsesStream
        raw = io.BytesIO()
        stream = ResponsesStream(raw, {"input": "x"})
        stream.write(b'{"error":{"message":"no"}}')
        self.assertEqual(raw.getvalue(), b'{"error":{"message":"no"}}')


class Route(unittest.TestCase):
    def serve(self, engine):
        self.engine = engine
        self.server = APIServer(("127.0.0.1", 0), engine, "test-model", "secret", 64, kv_slots=2)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.scheduler.close)

    def post(self, body, path="/v1/responses", key="secret"):
        head = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        request = Request(self.base + path, data=json.dumps(body).encode(), headers=head)
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    def error(self, body, **kwargs):
        with self.assertRaises(HTTPError) as caught:
            self.post(body, **kwargs)
        with caught.exception as response:
            return response.code, json.load(response)["error"]

    def test_a_response(self):
        self.serve(FakeEngine())
        answer = self.post({"model": "test-model", "input": "Hi", "instructions": "Be brief."})
        self.assertEqual((answer["object"], answer["status"], answer["model"]),
                         ("response", "completed", "test-model"))
        self.assertTrue(answer["id"].startswith("resp_"))
        self.assertEqual(answer["output_text"], "Héllo")
        self.assertEqual(answer["output"][-1]["content"][0]["text"], "Héllo")
        self.assertEqual(answer["usage"], {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14})
        self.assertIn("Be brief.", self.engine.prompts[0])
        self.assertIn("Hi", self.engine.prompts[0])

    def test_the_chat_route_is_unchanged_after_it(self):
        # the reshaping is the request's, not the connection's or the server's
        self.serve(FakeEngine())
        self.post({"model": "test-model", "input": "Hi"})
        chat = self.post({"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]},
                         path="/v1/chat/completions")
        self.assertEqual(chat["object"], "chat.completion")
        self.assertEqual(chat["choices"][0]["message"]["content"], "Héllo")

    def test_a_cut_answer(self):
        self.serve(FakeEngine(length_limited=True))
        answer = self.post({"model": "test-model", "input": "Hi", "max_output_tokens": 3})
        self.assertEqual(answer["status"], "incomplete")

    def events(self, body):
        head = {"Content-Type": "application/json", "Authorization": "Bearer secret"}
        request = Request(self.base + "/v1/responses", data=json.dumps(body).encode(), headers=head)
        with urlopen(request, timeout=10) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            text = response.read().decode()
        out = []
        for block in text.split("\n\n"):
            lines = block.split("\n")
            if len(lines) == 2 and lines[0].startswith("event: "):
                payload = json.loads(lines[1][len("data: "):])
                self.assertEqual(payload["type"], lines[0][len("event: "):])
                out.append(payload)
        self.assertNotIn("[DONE]", text)
        return out

    def test_a_stream_is_the_responses_event_sequence(self):
        self.serve(FakeEngine())
        events = self.events({"model": "test-model", "input": "Hi", "stream": True})
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[:4], ["response.created", "response.in_progress",
                                     "response.output_item.added", "response.content_part.added"])
        self.assertEqual(kinds[-4:], ["response.output_text.done", "response.content_part.done",
                                      "response.output_item.done", "response.completed"])
        self.assertEqual([event["sequence_number"] for event in events], list(range(len(events))))
        deltas = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
        self.assertEqual("".join(deltas), "Héllo")
        self.assertGreaterEqual(len(deltas), 2)                   # as the engine sent it, not at the end
        self.assertEqual(events[0]["response"]["status"], "in_progress")
        done = events[-1]["response"]
        self.assertEqual((done["status"], done["output_text"]), ("completed", "Héllo"))
        self.assertEqual(done["usage"], {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14})
        item = [event for event in events if event["type"] == "response.output_item.done"][0]["item"]
        self.assertEqual(item, done["output"][0])
        # the response a stream ends on is the one the request without `stream` returns
        plain = self.post({"model": "test-model", "input": "Hi"})
        for key in ("output_text", "status", "usage", "model", "object"):
            self.assertEqual(done[key], plain[key])
        self.assertEqual([o["type"] for o in done["output"]], [o["type"] for o in plain["output"]])

    def test_a_stream_cut_at_the_limit_ends_incomplete(self):
        self.serve(FakeEngine(length_limited=True))
        events = self.events({"model": "test-model", "input": "Hi", "stream": True})
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertEqual(events[-1]["response"]["incomplete_details"], {"reason": "max_output_tokens"})

    def test_an_error_before_the_stream_is_json(self):
        self.serve(FakeEngine())
        status, error = self.error({"model": "other", "input": "Hi", "stream": True})
        self.assertEqual(status, 404)
        status, error = self.error({"model": "test-model", "input": "Hi", "stream": True,
                                    "temperature": "hot"})
        self.assertEqual(status, 400)

    def test_refusals_and_the_key(self):
        self.serve(FakeEngine())
        status, error = self.error({"model": "test-model", "input": "Hi",
                                    "previous_response_id": "resp_1"})
        self.assertEqual((status, error["param"]), (400, "previous_response_id"))
        self.assertEqual(self.error({"model": "test-model", "input": "Hi"}, key="wrong")[0], 401)
        self.assertEqual(self.error({"model": "other", "input": "Hi"})[0], 404)
        self.assertEqual(self.engine.prompts, [])


if __name__ == "__main__":
    unittest.main()
