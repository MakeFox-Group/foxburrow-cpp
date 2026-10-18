"""The CPU KV tier through the endpoint (LLM_DESIGN §5.4): a conversation read
once, pushed off the card by others (their warm pages pass the card's pool),
then asked again: its prefix must come back from RAM (the daemon logs "back
from RAM") with nearly all of it cached and its first token far sooner than
its first read.

    kv_tier_check.py <base url> <ini> <repo dir> [prompt tokens]

The key comes from the INI's [llm] api_key and is never printed."""
import configparser
import glob
import json
import pathlib
import sys
import time
import urllib.request

base, ini, repo = sys.argv[1], sys.argv[2], sys.argv[3]
tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
cfg = configparser.ConfigParser(strict=False, interpolation=None)
cfg.read(ini)
key, model = cfg["llm"]["api_key"], cfg["llm"]["name"]
auth = {"Authorization": "Bearer " + key}
failures = 0


def check(ok, what):
    global failures
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    failures += 0 if ok else 1


def ask(content):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                       "max_tokens": 1, "temperature": 0}).encode()
    req = urllib.request.Request(base + "/api/v1/llm/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", **auth})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        usage = json.load(r)["usage"]
    return usage, time.time() - t


models = json.load(urllib.request.urlopen(urllib.request.Request(base + "/api/v1/llm/models", headers=auth)))["data"][0]
pages = models["kv_pages"]
# A conversation of T tokens leaves about T / 64 global pages and five
# sliding windows of 65 pages warm: enough others to pass the pool (and no
# more: RAM must still hold the first, beside theirs).
per = tokens // 64 + 5 * 65
others = pages // per + 3
files = sorted(glob.glob(repo + "/docs/*.md")) + sorted(glob.glob(repo + "/src/*.cpp")) + sorted(glob.glob(repo + "/src/*.cu"))
corpus = "".join(pathlib.Path(f).read_text(encoding="utf-8", errors="replace") for f in files)
chars = int(tokens * 3.6)
if len(corpus) < (others + 1) * chars:
    sys.exit(f"corpus {len(corpus)} chars, need {(others + 1) * chars}")
prompts = [f"Conversation {i}.\n\n" + corpus[i * chars:(i + 1) * chars] + "\n\nSummarize this." for i in range(others + 1)]

first, cold = ask(prompts[0])
print(f"conversation: {first['prompt_tokens']} tokens read in {cold:.2f} s; {others} others to push it off the card", flush=True)
for p in prompts[1:]:
    ask(p)
again, warm = ask(prompts[0])
cached = (again.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
check(cached >= again["prompt_tokens"] - 128,
      f"asked again: {cached} of {again['prompt_tokens']} tokens cached (from RAM: the card's pool passed since)")
check(warm < cold / 4, f"its first token in {warm:.2f} s against {cold:.2f} s read cold")
print("\nall ok" if failures == 0 else f"\n{failures} FAILED")
sys.exit(1 if failures else 0)
