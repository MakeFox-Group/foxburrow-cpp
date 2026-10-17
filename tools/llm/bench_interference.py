"""Decode while a long prompt is read: N conversations stream (from the
prefix cache), then one more arrives with a long uncached prompt. Prints the
streams' rates and longest silences before, during and after the read, and
the new prompt's first-token time: what the others see while someone starts
a long conversation. Tokens are counted exactly (each streamed chunk's
log-probabilities, one a token); a window is the time span itself, its edges
included in the silences. A stream that ended or failed inside a window is
said so. The key comes from the INI's [llm] api_key and is never printed.
Another server's OpenAI chat endpoint and the file holding its key measure
it the same way (vLLM serving the same model, for comparison); the model
name is still the INI's. Prompts are cut at about 3.6 characters a token,
which the text varies around widely: the prompts' real token counts, as
the server reports them, are printed. The streams ask for 3,000 tokens (a
server with a 32K context refuses a stream whose prompt is over 29,768).
No streams: the new prompt's first-token time alone.

    bench_interference.py <base url> <ini> <repo dir> <streams> <stream prompt tokens> <new prompt tokens>
                          [<chat completions url> <key file>]"""
import configparser
import glob
import json
import pathlib
import sys
import threading
import time
import urllib.request

base, ini, repo = sys.argv[1], sys.argv[2], sys.argv[3]
streams, stream_tokens, new_tokens = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
cfg = configparser.ConfigParser(strict=False, interpolation=None)
cfg.read(ini)
key, model = cfg["llm"]["api_key"], cfg["llm"]["name"]
url = base + "/api/v1/llm/chat/completions"
if len(sys.argv) == 8:
    sys.exit("another server's chat URL needs its key file")
if len(sys.argv) > 8:
    url, key = sys.argv[7], pathlib.Path(sys.argv[8]).read_text(encoding="utf-8").strip()

files = sorted(glob.glob(repo + "/docs/*.md")) + sorted(glob.glob(repo + "/src/*.cpp")) + sorted(glob.glob(repo + "/src/*.cu"))
corpus = "".join(pathlib.Path(f).read_text(encoding="utf-8", errors="replace") for f in files)
per = 3.6   # characters a token in this text, about
need = int(per * (streams * stream_tokens + new_tokens))
if len(corpus) < need:
    sys.exit(f"corpus {len(corpus)} chars, need {need}")
question = ("\n\nRewrite the text above in full, section by section, in plain prose, explaining every part at length. "
            "Do not stop early: write at least 5000 words.")
cuts, at = [], 0
for n in [stream_tokens] * streams + [new_tokens]:
    cuts.append(corpus[at:at + int(n * per)])
    at += int(n * per)
prompts = [f"Conversation {time.time()} {i}.\n\n" + c + question for i, c in enumerate(cuts)]


def request(content, max_tokens, stream):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0}
    if stream:
        body.update({"stream": True, "logprobs": True})
    return urllib.request.Request(url, data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})


# The streams' prompts read first, so they decode from the cache.
sizes = []
for p in prompts[:streams]:
    with urllib.request.urlopen(request(p, 1, False), timeout=1800) as r:
        sizes.append(json.load(r)["usage"]["prompt_tokens"])

stamps = [[] for _ in range(streams)]   # (time, tokens in the chunk)
ended = [None] * streams                # (time, why) once a stream stops


def stream_one(i):
    try:
        with urllib.request.urlopen(request(prompts[i], 3000, True), timeout=1800) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line[6:] == "[DONE]":
                    continue
                for c in json.loads(line[6:]).get("choices", []):
                    n = len((c.get("logprobs") or {}).get("content") or [])
                    if n:
                        stamps[i].append((time.time(), n))
                    if c.get("finish_reason"):
                        ended[i] = (time.time(), "finished: " + c["finish_reason"])
        if ended[i] is None:
            ended[i] = (time.time(), "closed")
    except Exception as e:   # (shown with the windows it spoils)
        ended[i] = (time.time(), "failed: " + type(e).__name__)


# (daemon threads: the streams are cut off, client gone, when this exits)
threads = [threading.Thread(target=stream_one, args=(i,), daemon=True) for i in range(streams)]
for t in threads:
    t.start()
time.sleep(8)   # past the streams' first steps
sent = time.time()
with urllib.request.urlopen(request(prompts[streams], 1, False), timeout=1800) as r:
    new_size = json.load(r)["usage"]["prompt_tokens"]
first = time.time()
time.sleep(4)
done = time.time()


def window(i, a, b):
    inside = [(t, n) for t, n in stamps[i] if a <= t < b]
    times = [a] + [t for t, _ in inside] + [b]
    rate = sum(n for _, n in inside) / (b - a)
    note = f"  [{ended[i][1]} inside]" if ended[i] and ended[i][0] < b else ""
    return f"{rate:5.1f} tok/s (longest silence {max(y - x for x, y in zip(times, times[1:])):.2f} s){note}"


print(f"new prompt of {new_size} tokens: first token {first - sent:.2f} s")
for i in range(streams):
    print(f"stream {i} ({sizes[i]} tokens): before {window(i, sent - 4, sent)}, during {window(i, sent, first)}, "
          f"after {window(i, first, done)}")
