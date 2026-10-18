"""Parallel long-context decode benchmark against the burrow's LLM endpoint:
N conversations, each a distinct ~T-token slice of the repository's docs and
sources. Each prompt is read once first (max_tokens 1) so the timed run starts
from the prefix cache; then all N are sent at once, C completion tokens each.
The key comes from the INI's [llm] api_key and is never printed; the timings
are the daemon's own llm[...] end: lines.

    bench_parallel.py <base url> <ini> <repo dir> <prompt tokens> <streams> [completion] [temperature]

(temperature 0, greedy, by default; above it, sampled. top_k 64 is sent either way:
a greedy draw ignores it.)"""
import configparser
import glob
import json
import pathlib
import sys
import threading
import urllib.request

base, ini, repo = sys.argv[1], sys.argv[2], sys.argv[3]
tokens, streams = int(sys.argv[4]), int(sys.argv[5])
completion = int(sys.argv[6]) if len(sys.argv) > 6 else 500
temperature = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
cfg = configparser.ConfigParser(strict=False, interpolation=None)
cfg.read(ini)
key, model = cfg["llm"]["api_key"], cfg["llm"]["name"]

files = sorted(glob.glob(repo + "/docs/*.md")) + sorted(glob.glob(repo + "/src/*.cpp")) + sorted(glob.glob(repo + "/src/*.cu"))
corpus = "".join(pathlib.Path(f).read_text(encoding="utf-8", errors="replace") for f in files)
chars = int(tokens * 3.6)   # 3.1-4.6 characters a token in this text (measured)
if len(corpus) < streams * chars:
    sys.exit(f"corpus {len(corpus)} chars, need {streams * chars}")
question = "\n\nSummarize the text above in five bullet points, then explain each in detail."
prompts = [f"Conversation {i}.\n\n" + corpus[i * chars:(i + 1) * chars] + question for i in range(streams)]


def ask(content, max_tokens, out=None):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                       "max_tokens": max_tokens, "temperature": temperature, "top_k": 64}).encode()
    req = urllib.request.Request(base + "/api/v1/llm/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=1800) as r:
        usage = json.load(r)["usage"]
    if out is not None:
        out.append(usage)
    return usage


for p in prompts:
    u = ask(p, 1)
    print(f"warm: prompt {u['prompt_tokens']}", flush=True)
results = []
threads = [threading.Thread(target=ask, args=(p, completion, results)) for p in prompts]
for t in threads:
    t.start()
for t in threads:
    t.join()
for u in results:
    print(f"timed: prompt {u['prompt_tokens']} completion {u['completion_tokens']}", flush=True)
if len(results) != streams:   # a timed request that failed printed its traceback and left no result
    sys.exit(f"{streams - len(results)} of {streams} requests failed")
