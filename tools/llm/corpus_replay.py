"""Prod's real requests at prod's rate against the burrow's LLM endpoint (LLM_DESIGN §8A).

The corpus's requests (corpus_build.py: the bot's own bodies, rebuilt from prod, with their images) are
sent as the bot sends them (streamed, "queue": false: a request the card cannot take now is refused at
once, and the bot moves down its chain), arriving at random (Poisson) at --per-minute, prod's busiest
15 minutes' rate by default (68 requests: 4.53 a minute), for --minutes. Each is a different user's
moment, so each reads its prompt cold but for the static system blocks the bodies share: the worst case
for the prefix cache, where workload_driver.py replays the conversations themselves with stand-in text.

A body is taken only if its prompt, estimated from the corpus's history count at Block 14's p99.9s
(3,455 of system blocks + 1.2196 x the count, 1,124 an image; the ratio was measured over the 2,714 base,
so this is on the safe side by up to 741) and its max_tokens, fits --cap; one body a user (each a
different user's: no two share a cached history), drawn at random.

    corpus_replay.py --corpus FILE --base URL --key-file F [--per-minute 4.53] [--minutes 15]
        [--cap 65536] [--model NAME] [--seed N] [--out FILE]

Prints the first token's time as the client sees it (replies that streamed text; those that were only a
call counted apart), the reply rates, the prompts' sizes and what was cached, refusals and failed streams
by cause, and the requests running and waiting on the card (its /models, twice a second; failed polls
counted)."""
import argparse
import json
import math
import pathlib
import random
import sys
import threading
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", required=True, help="corpus_build.py's --out (strata and body a line)")
ap.add_argument("--base", required=True, help="the burrow, e.g. http://10.0.2.120:15888")
ap.add_argument("--key-file", required=True)
ap.add_argument("--per-minute", type=float, default=68 / 15)
ap.add_argument("--minutes", type=float, default=15)
ap.add_argument("--cap", type=int, default=65536, help="the card's context: bodies estimated past it are left out")
ap.add_argument("--model", help="the model's name, in place of the bodies' own")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out")
args = ap.parse_args()
if not all(math.isfinite(x) and x > 0 for x in (args.per_minute, args.minutes)) or args.cap <= 0:
    sys.exit("--per-minute, --minutes and --cap must be finite and more than 0")

KEY = pathlib.Path(args.key_file).read_text(encoding="utf-8").strip()
HEADERS = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}


def estimate(strata, body):
    return 3455 + 1.2196 * strata["history_tokens"] + 1124 * strata.get("images", 0) + body.get("max_tokens", 2500)


rng = random.Random(args.seed)
expected = args.per_minute * args.minutes
# (no corpus has a million users: a rate past what any could feed is refused before its arrivals are drawn)
if expected > 1_000_000:
    sys.exit(f"{expected:.0f} requests expected: more than any corpus's users could feed")

arrivals, t = [], 0.0
while True:
    t += rng.expovariate(args.per_minute / 60)
    if t > args.minutes * 60:
        break
    arrivals.append(t)

# The bodies: one a user, drawn at random among the user's that fit (reservoir), then as many users as
# there are arrivals. A first pass keeps each line's offset alone; the second reads the lines drawn.
chosen, seen, no_user = {}, {}, 0
with open(args.corpus, "rb") as f:
    while True:
        offset = f.tell()
        line = f.readline()
        if not line:
            break
        rec = json.loads(line)
        if rec.get("user_id") is None:
            no_user += 1
            continue
        if estimate(rec["strata"], rec["body"]) > args.cap:
            continue
        user = str(rec["user_id"])
        seen[user] = seen.get(user, 0) + 1
        if rng.randrange(seen[user]) == 0:
            chosen[user] = offset
if no_user:
    print(f"({no_user} bodies with no user_id left out)")
users = sorted(chosen)
rng.shuffle(users)
if len(users) < len(arrivals):
    sys.exit(f"{len(users)} users have a body that fits --cap, for {len(arrivals)} arrivals")
picked = []
with open(args.corpus, "rb") as f:
    for user in users[:len(arrivals)]:
        f.seek(chosen[user])
        picked.append(json.loads(f.readline()))
        if args.model:
            picked[-1]["body"]["model"] = args.model
print(f"{len(arrivals)} requests over {args.minutes:g} minutes ({args.per_minute:.2f} a minute), one each of "
      f"{len(arrivals)} users of the {len(users)} with a body that fits {args.cap}; "
      f"{sum(1 for r in picked if r['strata'].get('images'))} with images", flush=True)

results, lock, samples = [], threading.Lock(), []
out = open(args.out, "w", encoding="utf-8") if args.out else None
T0 = time.time()


def send(i, rec):
    body = rec["body"]
    r = {"i": i, "user": str(rec["user_id"]), "images": rec["strata"].get("images", 0),
         "history": rec["strata"]["history_tokens"], "sent": time.time() - T0}
    req = urllib.request.Request(args.base + "/api/v1/llm/chat/completions", data=json.dumps(body).encode(),
                                 headers=HEADERS)
    first, usage, finish, done, texted, calls = None, {}, None, False, False, 0
    first_content = None   # (the reply's own text: what the bot shows, its thinking hidden)
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                ev = json.loads(data)
                usage = ev.get("usage") or usage
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    # (text alone: a call arrives whole once its arguments are, its first token not the client's)
                    if first is None and (d.get("content") or d.get("reasoning_content")):
                        first = time.time() - T0
                    if first_content is None and d.get("content"):
                        first_content = time.time() - T0
                    texted = texted or bool(d.get("content") or d.get("reasoning_content"))
                    calls += len(d.get("tool_calls") or [])
                    finish = ch.get("finish_reason") or finish
        r["status"] = 200 if done and usage and finish != "error" else "stream"
        if r["status"] != 200:
            r["error"] = (f"finish {finish}, usage {'yes' if usage else 'no'}, [DONE] {'yes' if done else 'no'}, "
                          f"text {'yes' if texted else 'no'}, calls {calls}")
    except urllib.error.HTTPError as e:
        r["status"] = e.code
        try:
            r["error"] = json.loads(e.read())["error"].get("code")
        except Exception:
            r["error"] = "unreadable"
    except Exception as e:
        r["status"], r["error"] = -1, type(e).__name__ + ": " + str(e)[:200]
    r["end"] = time.time() - T0
    r["prompt"] = usage.get("prompt_tokens")
    r["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    r["completion"] = usage.get("completion_tokens")
    r["finish"], r["calls"] = finish, calls
    # (a reply that is only a call arrives whole at its end: its first token is not the client's to see)
    if first is not None:   # (set by text alone)
        r["ttft"] = first - r["sent"]
        if first_content is not None:
            r["ttfc"] = first_content - r["sent"]
        if r["status"] == 200 and (r["completion"] or 0) > 1 and r["end"] > first:
            r["rate"] = (r["completion"] - 1) / (r["end"] - first)
    with lock:
        results.append(r)
        if out:
            out.write(json.dumps(r) + "\n")
            out.flush()


failed_polls = [0]


def sample(stop):
    req = urllib.request.Request(args.base + "/api/v1/llm/models", headers=HEADERS)
    while not stop.is_set():
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                d = json.load(resp)["data"][0]
            samples.append((d["running"], d["waiting"]))
        except Exception:
            failed_polls[0] += 1   # (whatever the cause: counted, as a busy card's would skew the shares)
        stop.wait(0.5)


stop = threading.Event()
sampler = threading.Thread(target=sample, args=(stop,), daemon=True)
sampler.start()
threads = []
for i, (at, rec) in enumerate(zip(arrivals, picked)):
    delay = at - (time.time() - T0)
    if delay > 0:
        time.sleep(delay)
    th = threading.Thread(target=send, args=(i, rec))
    th.start()
    threads.append(th)
for th in threads:
    th.join()
stop.set()
sampler.join()
if out:
    out.close()

q = lambda xs, p: xs[min(len(xs) - 1, int(p * (len(xs) - 1)))] if xs else float("nan")
ok = [r for r in results if r["status"] == 200]
bad = {}
for r in results:
    if r["status"] != 200:
        key = f"{r['status']} {r.get('error')}"
        bad[key] = bad.get(key, 0) + 1
ttft = sorted(r["ttft"] for r in ok if "ttft" in r)
ttfc = sorted(r["ttfc"] for r in ok if "ttfc" in r)
rate = sorted(r["rate"] for r in ok if "rate" in r)
prompt = sorted(r["prompt"] for r in ok if r.get("prompt"))
cached = sorted(r["cached"] or 0 for r in ok if r.get("prompt"))
img = sorted(r["ttft"] for r in ok if "ttft" in r and r["images"])
running = sorted(s[0] for s in samples)
only_calls = sum(1 for r in ok if "ttft" not in r and r["calls"] > 0)
no_text = sum(1 for r in ok if "ttft" not in r and r["calls"] == 0)
print(f"answered {len(ok)} of {len(results)} ({only_calls} only a call, no first token of theirs to see; "
      f"{no_text} with no text and no call); not: {bad or 'none'}")
print(f"first token (client) p50 {q(ttft, .5):.2f} s, p90 {q(ttft, .9):.2f}, p99 {q(ttft, .99):.2f}, max {q(ttft, 1):.2f} "
      f"(with images p50 {q(img, .5):.2f}, max {q(img, 1):.2f})")
print(f"first token of the reply's own text, after its thinking if any (what the bot shows; {len(ttfc)} replies): "
      f"p50 {q(ttfc, .5):.2f} s, p90 {q(ttfc, .9):.2f}, p99 {q(ttfc, .99):.2f}, max {q(ttfc, 1):.2f}")
print(f"reply rate p50 {q(rate, .5):.0f} tok/s, p10 {q(rate, .1):.0f}")
print(f"prompts p50 {q(prompt, .5)}, p90 {q(prompt, .9)}, max {q(prompt, 1)}; cached p50 {q(cached, .5)}")
if running:
    share = lambda k: 100 * sum(1 for x in running if x >= k) / len(running)
    print(f"running on the card: at most {running[-1]}; >=1 {share(1):.0f}% of the time, >=2 {share(2):.0f}%, "
          f">=4 {share(4):.0f}%; waiting at most {max(s[1] for s in samples)}")
print(f"load polls: {len(samples)} read, {failed_polls[0]} failed")
