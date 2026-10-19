"""A burst of N bot-shaped requests at once (LLM_DESIGN §8 Admission: no
request waits, refusals come exactly when the pool's pages or the slots run
out, no preemption under a 16-stream burst). The bodies are a recorded run's
(the workload driver's --bodies): each user's last one, the longest of its
conversation, for up to N users, so the burst is N distinct conversations at
prod's sizes. All are sent together and streamed; each one's status, first
token, finish and usage are kept (out.jsonl). Then the daemon's log over the
burst: each reply's queued time and first token, replies parked mid-reply
(the pool full: preemption) and requests refused.

    burst_check.py <base url> <ini> <bodies.jsonl> <n> <out.jsonl> <daemon log>

The key comes from the INI's [llm] api_key and is never printed."""
import configparser
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

base, ini, bodies_path, n, out_path, log_path = sys.argv[1:7]
n = int(n)
cfg = configparser.ConfigParser(strict=False, interpolation=None)
cfg.read(ini)
key = cfg["llm"]["api_key"]

last = {}
for line in open(bodies_path, encoding="utf-8"):
    body = json.loads(line)
    last[body.get("user")] = body   # (a later body of a user's conversation replaces its earlier)
bodies = list(last.values())[-n:]
if len(bodies) < n:
    sys.exit(f"{len(bodies)} users' bodies in {bodies_path}, {n} wanted")

log_mark = os.path.getsize(log_path)
results = [None] * n
start = threading.Barrier(n)


def send(i, body):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/api/v1/llm/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    rec = {"user": body.get("user"), "status": None, "first": None, "finish": None, "usage": None, "id": None}
    start.wait()
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            rec["status"] = resp.status
            for raw in resp:
                s = raw.decode("utf-8", "replace").strip()
                if not s.startswith("data:") or s == "data: [DONE]":
                    continue
                ev = json.loads(s[5:])
                rec["id"] = ev.get("id", rec["id"])
                if ev.get("usage"):
                    rec["usage"] = ev["usage"]
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    if rec["first"] is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                        rec["first"] = time.time() - t0
                    rec["finish"] = ch.get("finish_reason") or rec["finish"]
    except urllib.error.HTTPError as e:
        rec["status"] = e.code
        try:
            rec["error"] = json.loads(e.read())["error"].get("code")
        except Exception:
            rec["error"] = "unreadable"
    except Exception as e:
        rec["status"] = -1
        rec["error"] = type(e).__name__ + ": " + str(e)[:200]
    rec["end"] = time.time() - t0
    results[i] = rec


threads = [threading.Thread(target=send, args=(i, b)) for i, b in enumerate(bodies)]
for t in threads:
    t.start()
for t in threads:
    t.join()
time.sleep(1)   # (the daemon's end lines written after the streams close)

with open(out_path, "w", encoding="utf-8") as out:
    for r in results:
        out.write(json.dumps(r) + "\n")
with open(log_path, encoding="utf-8", errors="replace") as f:
    f.seek(log_mark)
    tail = f.read()
ends = {m.group(1): (float(m.group(2)), float(m.group(3)))
        for m in re.finditer(r"llm\[(\S+)\] end: .*?queued ([0-9.]+) s, first token (-?[0-9.]+) s", tail)}
parks = re.findall(r"a reply parked at (\d+) tokens", tail)


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))] if v else float("nan")


ok = [r for r in results if r["status"] == 200]
refused = [r for r in results if r["status"] != 200]
prompts = [r["usage"]["prompt_tokens"] for r in ok if r["usage"]]
queued = [ends[r["id"]][0] for r in ok if r["id"] in ends]
first_daemon = [ends[r["id"]][1] for r in ok if r["id"] in ends and ends[r["id"]][1] >= 0]
print(f"{n} conversations at once: {len(ok)} answered, {len(refused)} refused "
      + (str(sorted({(r['status'], r.get('error')) for r in refused})) if refused else ""))
if prompts:
    print(f"  prompts: {sum(prompts)} tokens in all, p50 {pct(prompts, 50)}, max {max(prompts)}")
print(f"  replies parked mid-reply (the pool full): {len(parks)}" + (f" (at {', '.join(parks)} tokens)" if parks else ""))
print(f"  queued (daemon): max {max(queued) if queued else float('nan'):.2f} s")
print(f"  first token (daemon): p50 {pct(first_daemon, 50):.2f}, max {max(first_daemon) if first_daemon else float('nan'):.2f} s; "
      f"(client) p50 {pct([r['first'] for r in ok if r['first'] is not None], 50):.2f} s")
print(f"  finished: {sorted((r['finish'] or 'none') for r in ok)}")
