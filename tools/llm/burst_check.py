"""A burst of N bot-shaped requests at once (LLM_DESIGN §8 Admission: no
request waits, refusals come exactly when the pool's pages or the slots run
out, no preemption under a 16-stream burst). The bodies are a recorded run's
(the workload driver's --bodies): each user's last one (its conversation as
it stood last), for the N users last seen in the run, so the burst is N
distinct conversations at prod's sizes. All are sent together and
streamed; each one's status, first token, finish and usage are kept
(out.jsonl). Then the daemon's log over the burst: each reply's queued time
and first token, and replies parked mid-reply (the pool full: preemption).
It reports what happened: refusals and parks are counted, not failures of
the tool.

The daemon must serve the burst alone: its park line names no request, so a
park in the window is counted as the burst's. Idle before (refused to start
otherwise) and after, on its models list, and no other request's end line
in the window; the log not rotated or truncated during the burst (the 4 KiB
before the mark unchanged); every answered request's end line found, and
named (its stream's id); no send or read failed. Otherwise the counts are
said to be incomplete and the exit status is 1.

    burst_check.py <base url> <ini> <bodies.jsonl> <n> <out.jsonl> <daemon log>

The key comes from the INI's [llm] api_key and is never printed."""
import configparser
import json
import os
import re
import statistics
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


def load():
    req = urllib.request.Request(base + "/api/v1/llm/models", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=30) as r:
        m = json.load(r)["data"][0]
    return m["running"], m["waiting"]


last = {}
for i, line in enumerate(open(bodies_path, encoding="utf-8")):
    body = json.loads(line)
    user = body.get("user") or f"(no user, line {i})"
    last.pop(user, None)   # (moved to the end: the users in the order last seen)
    last[user] = body
bodies = list(last.values())[-n:]
if len(bodies) < n:
    sys.exit(f"{len(bodies)} users' bodies in {bodies_path}, {n} wanted")
idle = load()
if idle != (0, 0):
    sys.exit("the daemon is not idle (running, waiting: %s): a park in the window could be another's" % (idle,))

log_stat = os.stat(log_path)
log_mark = log_stat.st_size


def before_mark():
    """The 4 KiB of the log before the mark (a truncation rewrites or drops them)."""
    with open(log_path, "rb") as f:
        f.seek(max(0, log_mark - 4096))
        return f.read(min(4096, log_mark))


log_head = before_mark()
results = [None] * n
start = threading.Barrier(n, timeout=60)


def send(i, body):
    rec = {"user": None, "status": None, "first": None, "finish": None, "usage": None, "id": None, "end": None}
    try:
        rec["user"] = body.get("user")
        body = dict(body, stream=True, stream_options={"include_usage": True})
        req = urllib.request.Request(base + "/api/v1/llm/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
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
                    rec["id"] = ev.get("id") or rec["id"]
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
        rec["end"] = time.time() - t0
    except threading.BrokenBarrierError:
        rec["status"], rec["error"] = -1, "the burst did not start together (a sender failed before it)"
    except Exception as e:
        rec["status"], rec["error"] = -1, type(e).__name__ + ": " + str(e)[:200]
        start.abort()   # (the others are not left waiting for this one)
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
now = os.stat(log_path)
rotated = now.st_ino != log_stat.st_ino or now.st_size < log_mark or before_mark() != log_head
tail = ""
if not rotated:
    with open(log_path, encoding="utf-8", errors="replace") as f:
        f.seek(log_mark)
        tail = f.read()
ends = {m.group(1): (float(m.group(2)), float(m.group(3)))
        for m in re.finditer(r"llm\[(\S+)\] end: .*?queued ([0-9.]+) s, first token (-?[0-9.]+) s", tail)}
parks = re.findall(r"a reply parked at (\d+) tokens", tail)

ok = [r for r in results if r["status"] == 200]
refused = [r for r in results if r["status"] not in (200, -1)]
failed = [r for r in results if r["status"] == -1]
found = [r for r in ok if r["id"] in ends]
ours = {r["id"] for r in results if r["id"]}
unnamed = [r for r in ok if not r["id"]]   # (answered, its stream naming no id: its end line cannot be told apart)
# (another client's requests ended in the window; not judged when one of ours is unnamed)
others = sorted(set(ends) - ours) if not unnamed else []
prompts = [r["usage"]["prompt_tokens"] for r in ok if r["usage"]]
queued = [ends[r["id"]][0] for r in found]
first_daemon = [ends[r["id"]][1] for r in found if ends[r["id"]][1] >= 0]
first_client = [r["first"] for r in ok if r["first"] is not None]
idle_after = load()
# (an unnamed one is never found, so `found` alone catches it; `unnamed` says so outright)
complete = not rotated and len(found) == len(ok) and not failed and not unnamed and not others and idle_after == (0, 0)


def med(v):
    return statistics.median(v) if v else float("nan")


print(f"{n} conversations at once: {len(ok)} answered, {len(refused)} refused"
      + (f" {sorted({(r['status'], r.get('error')) for r in refused})}" if refused else "")
      + (f", {len(failed)} failed to send or read: {sorted({r.get('error') for r in failed})}" if failed else ""))
print(f"  the daemon's log: {'ROTATED or truncated during the burst, not read' if rotated else f'{len(found)} of {len(ok)} answered requests end lines found'}"
      + (f"; {len(unnamed)} answered requests whose stream named no id (other clients not judged:"
         f" {len(set(ends) - ours)} end lines not ours by id, theirs or unnamed ones)" if unnamed else "")
      + (f"; {len(others)} other requests ended in the window" if others else "")
      + (f"; not idle after (running, waiting: {idle_after})" if idle_after != (0, 0) else ""))
if prompts:
    print(f"  prompts: {sum(prompts)} tokens in all, median {med(prompts):.0f}, max {max(prompts)}")
print(f"  replies parked mid-reply (the pool full): {len(parks)}" + (f" (at {', '.join(parks)} tokens)" if parks else ""))
print(f"  queued (daemon): max {max(queued) if queued else float('nan'):.2f} s")
print(f"  first token: the daemon's median {med(first_daemon):.2f}, max {max(first_daemon) if first_daemon else float('nan'):.2f} s;"
      f" the client's median {med(first_client):.2f} s")
print(f"  finished: {sorted((r['finish'] or 'none') for r in ok)}")
if not complete:
    print("  INCOMPLETE: the counts above do not cover the whole burst alone (see above)")
    sys.exit(1)
