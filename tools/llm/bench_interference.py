"""Decode while a long prompt is read: N conversations stream (from the
prefix cache), then one more arrives with a long uncached prompt. Prints the
streams' token gaps and rates before, during and after the read, and the new
prompt's first-token time: what the others see while someone starts a long
conversation. The key comes from the INI's [llm] api_key and is never
printed.

    bench_interference.py <base url> <ini> <repo dir> <streams> <stream prompt tokens> <new prompt tokens>"""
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

files = sorted(glob.glob(repo + "/docs/*.md")) + sorted(glob.glob(repo + "/src/*.cpp")) + sorted(glob.glob(repo + "/src/*.cu"))
corpus = "".join(pathlib.Path(f).read_text(encoding="utf-8", errors="replace") for f in files)
per = 3.6   # characters a token in this text, about
need = int(per * (streams * stream_tokens + new_tokens))
if len(corpus) < need:
    sys.exit(f"corpus {len(corpus)} chars, need {need}")
question = "\n\nSummarize the text above in detail, section by section."
cuts, at = [], 0
for n in [stream_tokens] * streams + [new_tokens]:
    cuts.append(corpus[at:at + int(n * per)])
    at += int(n * per)
prompts = [f"Conversation {time.time()} {i}.\n\n" + c + question for i, c in enumerate(cuts)]


def request(content, max_tokens, stream):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0}
    if stream:
        body["stream"] = True
    return urllib.request.Request(base + "/api/v1/llm/chat/completions", data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})


# The streams' prompts read first, so they decode from the cache.
for p in prompts[:streams]:
    with urllib.request.urlopen(request(p, 1, False), timeout=1800) as r:
        json.load(r)

stamps = [[] for _ in range(streams)]


def stream_one(i):
    with urllib.request.urlopen(request(prompts[i], 4000, True), timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data: ") and line[6:] != "[DONE]":
                if any(c.get("delta", {}).get("content") for c in json.loads(line[6:]).get("choices", [])):
                    stamps[i].append(time.time())


# (daemon threads: the streams are cut off, client gone, when this exits)
threads = [threading.Thread(target=stream_one, args=(i,), daemon=True) for i in range(streams)]
for t in threads:
    t.start()
time.sleep(4)
sent = time.time()
with urllib.request.urlopen(request(prompts[streams], 1, False), timeout=1800) as r:
    json.load(r)
first = time.time()
time.sleep(4)
done = time.time()


def window(ts, a, b):
    inside = [t for t in ts if a <= t < b]
    gaps = [y - x for x, y in zip(inside, inside[1:])]
    rate = (len(inside) - 1) / (inside[-1] - inside[0]) if len(inside) > 1 else 0.0
    return rate, max(gaps) if gaps else 0.0


print(f"new prompt of about {new_tokens} tokens: first token {first - sent:.2f} s")
for i in range(streams):
    before, during, after = window(stamps[i], sent - 3, sent), window(stamps[i], sent, first), window(stamps[i], first, done)
    print(f"stream {i}: before {before[0]:5.1f} tok/s (max gap {before[1]:.2f} s), "
          f"during {during[0]:5.1f} tok/s (max gap {during[1]:.2f} s), after {after[0]:5.1f} tok/s")
