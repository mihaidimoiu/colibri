"""36 different chat requests to a running server, one after another: per request the wall time, the tokens, a hash of the text."""
import hashlib, json, sys, time, urllib.request
BASE, OUT = sys.argv[1], sys.argv[2]
TOPICS = ["a refrigerator", "a bicycle's gears", "the tides", "a compiler", "sourdough bread", "a suspension bridge",
          "the human heart", "a jet engine", "photosynthesis", "a search engine's index", "a mortgage", "a coral reef"]
FORMS = ["Explain how {} works, step by step.", "Write a short lesson plan for teaching children about {}.",
         "List the five most common misunderstandings about {} and correct each."]
def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read()), time.time() - t
model = json.loads(urllib.request.urlopen(BASE + "/v1/models", timeout=60).read())["data"][0]["id"]
rows = []
for f, form in enumerate(FORMS):            # three blocks of twelve: no prompt is sent twice
    for t, topic in enumerate(TOPICS):
        r, wall = post("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": form.format(topic)}],
                                                 "max_tokens": 128, "temperature": 0})
        m = r["choices"][0]["message"]
        text = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
        u = r["usage"]
        rows.append({"block": f + 1, "n": f * 12 + t + 1, "wall": round(wall, 3), "completion_tokens": u["completion_tokens"],
                     "prompt_tokens": u["prompt_tokens"], "sha": hashlib.sha256(text.encode()).hexdigest()[:16]})
        print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(OUT, "w"), indent=1)
for b in (1, 2, 3):
    rs = [x for x in rows if x["block"] == b]
    print("block %d: %d tokens in %.1f s = %.2f tok/s" % (b, sum(x["completion_tokens"] for x in rs), sum(x["wall"] for x in rs),
          sum(x["completion_tokens"] for x in rs) / sum(x["wall"] for x in rs)), flush=True)
