"""The quality gate's comparison (LLM_DESIGN §8): the same requests on a
reference server and a candidate, greedy, with the top 20 log-probabilities
of every token, compared position by position.

For each request (one JSON body a line in --bodies: the workload driver's
--bodies, or the corpus builder's requests) both servers decode greedily
(temperature 0) up to --max-tokens with thinking off, so the answers
themselves are compared; then:
- greedy agreement: how many leading tokens are the same, and whether all
  of the first --max-tokens are;
- KL divergence KL(reference || candidate) of the next-token distribution
  at every position both still share (through the first that differs,
  whose context is still the same), over the union of the two top-20 lists:
  a token one side does not list gets that side's 20th log-probability
  (the most it can have), and each side is renormalised over the union
  (tokens are compared by their text: byte tokens, all printed as U+FFFD,
  are one entry, their probabilities added -- so two different byte
  tokens count as agreeing);
- tool calls: every call's arguments parse as JSON, name a declared tool
  and carry its required parameters; response_format json answers parse.
The option ships only if the candidate is indistinguishable (the owner's
"quality first"); the thresholds are the gate's decision, this prints the
numbers.

    quality_gate.py --bodies FILE --ref URL|file:PATH [--ref-api foxburrow|openai] [--ref-key-file F]
                    --cand URL|file:PATH [--cand-api foxburrow|openai] [--cand-key-file F]
                    [--ini INI] [--max-tokens 256] [--limit N] [--out FILE]
    quality_gate.py --bodies FILE --record PATH --ref URL [--ref-api ...] [--ref-key-file F] [...]

Two servers that cannot run at once (one card): --record queries --ref
alone and writes its responses, one JSON line a request; a later
comparison names that file as file:PATH for either side. A foxburrow
server's key comes from the INI's [llm] api_key unless a key file is
given."""
import argparse
import configparser
import json
import math
import pathlib
import sys
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--bodies", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--ref-api", choices=["foxburrow", "openai"], default="foxburrow")
ap.add_argument("--ref-key-file")
ap.add_argument("--cand")
ap.add_argument("--record", help="query --ref alone and write its responses here")
ap.add_argument("--cand-api", choices=["foxburrow", "openai"], default="foxburrow")
ap.add_argument("--cand-key-file")
ap.add_argument("--ini", default="conf/foxburrow.ini")
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--limit", type=int)
ap.add_argument("--out")
args = ap.parse_args()
if not args.record and not args.cand:
    ap.error("--cand is needed to compare (or --record to record --ref alone)")

cfg = configparser.ConfigParser(strict=False, interpolation=None)
cfg.read(args.ini)
ini_key = cfg["llm"]["api_key"] if cfg.has_section("llm") else ""


def key_of(path):
    return pathlib.Path(path).read_text(encoding="utf-8").strip() if path else ini_key


SERVERS = {"ref": (args.ref, args.ref_api, key_of(args.ref_key_file)),
           "cand": (args.cand or "", args.cand_api, key_of(args.cand_key_file))}
# A side given as file:PATH answers from a recording (--record's lines, by request index).
RECORDED = {}
for which, (where, _, _) in SERVERS.items():
    if where.startswith("file:"):
        RECORDED[which] = {}
        for line in open(where[5:], encoding="utf-8"):
            if line.strip():
                e = json.loads(line)
                RECORDED[which][e["request"]] = (e.get("response"), e.get("error"))


def complete(which, body, index):
    if which in RECORDED:
        return RECORDED[which].get(index, (None, "not in the recording"))
    base, api, key = SERVERS[which]
    route = "/api/v1/llm/chat/completions" if api == "foxburrow" else "/v1/chat/completions"
    req = urllib.request.Request(base + route, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read()[:300]!r}"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def gated(body):
    """The request as both servers get it: greedy, log-probabilities, thinking off, whole."""
    b = {k: v for k, v in body.items() if k not in ("stream", "stream_options", "reasoning", "queue", "seed")}
    b.update({"temperature": 0, "max_tokens": args.max_tokens, "logprobs": True, "top_logprobs": 20,
              "chat_template_kwargs": {"enable_thinking": False}, "stream": False})
    return b


def positions(resp):
    """The answer's tokens with their log-probabilities, and its choice; None when it has none to compare
    (no choices, or an answer whose tokens came without log-probabilities)."""
    choices = resp.get("choices") or []
    if not choices:
        return None
    choice = choices[0]
    lps = (choice.get("logprobs") or {}).get("content") or []
    message = choice.get("message") or {}
    if not lps and (message.get("content") or message.get("tool_calls")):
        return None
    return lps, choice


def finite(logprob):
    """A log-probability held to -100 at least (-inf, or vLLM's -9999, would make a 0 to divide by)."""
    return max(-100.0, logprob)


def logaddexp(a, b):
    """log(exp(a) + exp(b)), stable for very negative (or -inf) log-probabilities."""
    m = max(a, b)
    return m if m == -math.inf else m + math.log1p(math.exp(-abs(a - b)))


def distribution(entry, union, floor):
    # (tokens whose text is the same -- byte tokens all print as U+FFFD -- add up)
    lp = {}
    for t in entry.get("top_logprobs") or []:
        v = finite(t["logprob"])
        lp[t["token"]] = logaddexp(lp[t["token"]], v) if t["token"] in lp else v
    logs = [lp.get(tok, floor) for tok in union]
    top = max(logs)
    raw = [math.exp(x - top) for x in logs]   # (the largest made 0 first: no underflow to all zeros)
    s = sum(raw)
    return [x / s for x in raw]


def kl(ref_entry, cand_entry):
    union = sorted({t["token"] for t in ref_entry.get("top_logprobs") or []}
                   | {t["token"] for t in cand_entry.get("top_logprobs") or []})
    if not union:
        return 0.0
    # (a side without top log-probabilities gives every token the default, a uniform distribution
    # whatever the default's value)
    floor_r = min((finite(t["logprob"]) for t in ref_entry.get("top_logprobs") or []), default=finite(-math.inf))
    floor_c = min((finite(t["logprob"]) for t in cand_entry.get("top_logprobs") or []), default=finite(-math.inf))
    p, q = distribution(ref_entry, union, floor_r), distribution(cand_entry, union, floor_c)
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)


def calls_valid(choice, tools):
    """(calls made, calls valid): arguments JSON, a declared tool, its required parameters present."""
    declared = {}
    for t in tools or []:
        fn = t.get("function") or {}
        declared[fn.get("name")] = (fn.get("parameters") or {}).get("required") or []
    made = valid = 0
    for call in (choice.get("message") or {}).get("tool_calls") or []:
        made += 1
        fn = call.get("function") or {}
        try:
            arguments = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            continue
        if fn.get("name") in declared and isinstance(arguments, dict) and all(r in arguments for r in declared[fn.get("name")]):
            valid += 1
    return made, valid


def json_valid(choice, body):
    rf = body.get("response_format") or {}
    if rf.get("type") not in ("json_object", "json_schema"):
        return None
    try:
        json.loads((choice.get("message") or {}).get("content") or "")
        return True
    except json.JSONDecodeError:
        return False


def pct(v, p):
    v = sorted(v)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)] if v else float("nan")


bodies = [json.loads(line) for line in open(args.bodies, encoding="utf-8") if line.strip()]
if args.limit:
    bodies = bodies[:args.limit]
if args.record:
    errors = 0
    with open(args.record, "w", encoding="utf-8") as rec:
        for i, body in enumerate(bodies):
            resp, err = complete("ref", gated(body), i)
            errors += err is not None
            rec.write(json.dumps({"request": i, "response": resp, "error": err}) + "\n")
            rec.flush()
            print(f"request {i}: {'error ' + err if err else 'recorded'}", flush=True)
    print(f"{len(bodies)} requests recorded, {errors} failed")
    sys.exit(1 if errors else 0)
out = open(args.out, "w", encoding="utf-8") if args.out else None
kls, agreements, identical, failures = [], [], 0, []
empty = {"ref": 0, "cand": 0, "both": 0}
# The tokens a reply ends on, as the two servers print them (one may list the one it stopped on, one
# not); nothing else, a newline or a tag included, excuses a token more.
END_TOKENS = {"", "<eos>", "<turn|>", "<end_of_turn>"}
calls = {"ref": [0, 0], "cand": [0, 0]}
jsons = {"ref": [0, 0], "cand": [0, 0]}
for i, body in enumerate(bodies):
    b = gated(body)
    got = {}
    for which in ("ref", "cand"):
        resp, err = complete(which, b, i)
        if err:
            failures.append((i, which, err))
        got[which] = resp
    if not got["ref"] or not got["cand"]:
        continue
    sides = {which: positions(got[which]) for which in ("ref", "cand")}
    missing = [which for which in ("ref", "cand") if not sides[which]]
    if missing:
        failures.append((i, "+".join(missing), "an answer without choices, or tokens without log-probabilities"))
        continue
    (rp, rc), (cp, cc) = sides["ref"], sides["cand"]
    # (tool calls and JSON counted for every answer, an empty one included: an empty answer to a JSON
    # request is an invalid one)
    for which, choice in (("ref", rc), ("cand", cc)):
        made, valid = calls_valid(choice, b.get("tools"))
        calls[which][0] += made
        calls[which][1] += valid
        j = json_valid(choice, b)
        if j is not None:
            jsons[which][0] += 1
            jsons[which][1] += int(j)
    if not rp or not cp:
        # (an empty answer is nothing to agree with: counted apart, out of the agreement and KL figures)
        side = "both" if not rp and not cp else "ref" if not rp else "cand"
        empty[side] += 1
        if out:
            out.write(json.dumps({"request": i, "empty": side, "agree": None, "ref_tokens": len(rp),
                                  "cand_tokens": len(cp), "kl_mean": None, "kl_max": None}) + "\n")
            out.flush()
        print(f"request {i}: empty answer ({side}), not compared", flush=True)
        continue
    agree = 0
    while agree < min(len(rp), len(cp)) and rp[agree]["token"] == cp[agree]["token"]:
        agree += 1
    agreements.append(agree)
    # Identical: every token of the shorter answer agrees, and the longer has at most one more, an end
    # token, both having stopped on their own and the same way (a reply cut at the limit was not ending
    # there; a tool call's reply ends "tool_calls").
    longer = rp if len(rp) > len(cp) else cp
    finish = rc.get("finish_reason")
    both_stopped = finish in ("stop", "tool_calls") and finish == cc.get("finish_reason")
    extra_ok = len(rp) == len(cp) or (abs(len(rp) - len(cp)) == 1 and both_stopped
                                      and longer[-1]["token"] in END_TOKENS)
    if agree == min(len(rp), len(cp)) and extra_ok:
        identical += 1
    shared = min(agree + 1, len(rp), len(cp))   # (through the first difference: its context is the same)
    position_kls = [kl(rp[k], cp[k]) for k in range(shared)]
    kls.extend(position_kls)
    if out:
        out.write(json.dumps({"request": i, "agree": agree, "ref_tokens": len(rp), "cand_tokens": len(cp),
                              "kl_mean": sum(position_kls) / len(position_kls) if position_kls else None,
                              "kl_max": max(position_kls) if position_kls else None}) + "\n")
        out.flush()
    print(f"request {i}: {agree} tokens agree of {len(rp)}/{len(cp)}, KL mean "
          f"{(sum(position_kls) / len(position_kls)) if position_kls else float('nan'):.2e}", flush=True)

n = len(agreements)
kl_mean = sum(kls) / len(kls) if kls else float("nan")
print(f"{n} of {len(bodies)} requests compared; failures {len(failures)}" + "".join(f"\n  {f}" for f in failures[:10]))
print(f"empty answers (not compared): reference only {empty['ref']}, candidate only {empty['cand']}, "
      f"both {empty['both']}")
if n:
    print(f"greedy agreement: {identical} of {n} identical over their first {args.max_tokens} tokens; "
          f"leading tokens agreeing p50 {pct(agreements, 50)}, p10 {pct(agreements, 10)}")
    if kls:
        print(f"KL(reference || candidate) over {len(kls)} positions: mean {kl_mean:.3e}, "
              f"p99 {pct(kls, 99):.3e}, max {max(kls):.3e}")
    else:
        print("KL: no positions to compare")
for which in ("ref", "cand"):
    print(f"{which}: tool calls {calls[which][1]} valid of {calls[which][0]}; JSON answers {jsons[which][1]} valid of "
          f"{jsons[which][0]}")
# (the whole result on one line, for a script to show: post_matrix.sh greps it)
print(f"summary: {n} of {len(bodies)} compared, {identical} identical, failures {len(failures)}, empty "
      f"ref/cand/both {empty['ref']}/{empty['cand']}/{empty['both']}, KL mean {kl_mean:.3e}, tool calls valid "
      f"ref {calls['ref'][1]}/{calls['ref'][0]} cand {calls['cand'][1]}/{calls['cand'][0]}, JSON valid "
      f"ref {jsons['ref'][1]}/{jsons['ref'][0]} cand {jsons['cand'][1]}/{jsons['cand'][0]}")
if out:
    out.close()
sys.exit(1 if failures else 0)
