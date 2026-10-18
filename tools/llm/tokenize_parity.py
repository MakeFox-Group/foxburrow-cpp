"""Tokenizer and chat-template parity (LLM_DESIGN §8): the same chat bodies
tokenized by two servers, token for token.

Each body (one JSON line in --bodies, as the workload driver's --bodies or
the corpus builder's requests) is rendered by the server's own chat template
with the generation prompt, its tools, and thinking as foxburrow's chat path
reads the body (llm_http.cpp thinking_requested: chat_template_kwargs.
enable_thinking, else reasoning.enabled, else a reasoning effort but "none",
else a reasoning max_tokens; else off), said explicitly to both, and
tokenized: foxburrow's /api/v1/llm/tokenize, vLLM's /tokenize. Identical ids
mean the tokenizer and the template agree for that body; the first
difference is printed with the ids around it (and vLLM's token texts, from
the side that gave them).

Bodies with images, or whose text spells a special token, differ by design
(each server expands images its own way; foxburrow reads such text as
characters): they are reported apart, not as differences. A difference
inside the tool declarations may be vLLM's (it re-dumps tools through
pydantic, nulls included) rather than the template's.

    tokenize_parity.py --bodies FILE --record PATH --server URL [--api foxburrow|openai] [--key-file F]
                       [--model NAME] [--ini INI] [--limit N]
    tokenize_parity.py --bodies FILE --a PATH --b PATH [--limit N]

Two servers that cannot run at once (one card): each is recorded alone,
then the two recordings compared (each entry carries its body's hash, so a
recording of other bodies is refused). A foxburrow server's key comes from
the INI's [llm] api_key unless a key file is given; a vLLM server's only
from a key file. --model names the model to vLLM (else the body's)."""
import argparse
import configparser
import hashlib
import json
import pathlib
import sys
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--bodies", required=True)
ap.add_argument("--record", help="tokenize the bodies on --server and write the ids here")
ap.add_argument("--server")
ap.add_argument("--api", choices=["foxburrow", "openai"], default="foxburrow")
ap.add_argument("--key-file")
ap.add_argument("--model", help="the model name sent to vLLM (else the body's)")
ap.add_argument("--tokenizer", help="the model's tokenizer.json, for its special tokens (else the INI's [llm] dir's)")
ap.add_argument("--ini", default="conf/foxburrow.ini")
ap.add_argument("--a", help="a recording to compare")
ap.add_argument("--b", help="the recording to compare it with")
ap.add_argument("--limit", type=int)
args = ap.parse_args()
if args.record and not args.server:
    ap.error("--record needs --server")
if not args.record and not (args.a and args.b):
    ap.error("either --record with --server, or --a and --b to compare")

bodies = [json.loads(line) for line in open(args.bodies, encoding="utf-8") if line.strip()]
if args.limit:
    bodies = bodies[:args.limit]


def thinking(body):
    """Whether foxburrow's chat path thinks for this body: llm_http.cpp thinking_requested, rule for rule."""
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and isinstance(kwargs.get("enable_thinking"), bool):
        return kwargs["enable_thinking"]
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict):
        if isinstance(reasoning.get("enabled"), bool):
            return reasoning["enabled"]
        if isinstance(reasoning.get("effort"), str):
            return reasoning["effort"] != "none"
        if "max_tokens" in reasoning:
            return True
    return False


_specials = None
_specials_read = False


def special_tokens():
    """The tokenizer's added tokens' texts (all of its tokenizer.json's added tokens, special or not: an HF
    tokenizer cuts each out of text whole, whereas foxburrow reads such text as characters; Gemma 4's 24 are
    all special), or None when there is no tokenizer to read (said once). Read at the first difference only,
    so a run without one needs none."""
    global _specials, _specials_read
    if _specials_read:
        return _specials
    _specials_read = True
    path = args.tokenizer
    if not path:
        cfg = configparser.ConfigParser(strict=False, interpolation=None)
        cfg.read(args.ini)
        # (as given, as the daemon reads it: a relative dir against the working directory, the repository
        # its unit runs from and this is run from)
        model_dir = cfg.get("llm", "dir", fallback="")
        path = str(pathlib.Path(model_dir) / "tokenizer.json") if model_dir else ""
    if not path or not pathlib.Path(path).exists():
        print("(no tokenizer.json to tell differences by design by: give --tokenizer, or an INI whose [llm] dir "
              "has one; such differences are counted as differences)")
        return None
    with open(path, encoding="utf-8") as f:
        added = json.load(f).get("added_tokens") or []
    _specials = sorted({t["content"] for t in added if t.get("content")}, key=len, reverse=True)
    return _specials


def strings(value):
    """Every string in a JSON value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def by_design(body, specials):
    """Why the two servers' ids differ for this body by design, or None: images, or text anywhere in it (a
    message, a tool call's arguments, a tool's description) that spells a special token."""
    for m in body.get("messages") or []:
        if not isinstance(m, dict) or not isinstance(m.get("content"), list):
            continue
        if any(isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image_embeds") for p in m["content"]):
            return "images"
    # (without the tokenizer's tokens, text that spells one cannot be told: counted as a difference)
    if specials is None:
        return None
    for s in strings(body):
        if any(t in s for t in specials):
            return "special-token text"
    return None


def body_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def request_of(body, api):
    """The tokenize request for one chat body: its messages and tools, its thinking said explicitly."""
    ask = {"messages": body["messages"]}
    if body.get("tools"):
        ask["tools"] = body["tools"]
    if api == "foxburrow":
        ask["chat_template_kwargs"] = {"enable_thinking": thinking(body)}
    else:
        ask.update({"add_generation_prompt": True, "return_token_strs": True,
                    "chat_template_kwargs": {"enable_thinking": thinking(body)}})
        if args.model or body.get("model"):
            ask["model"] = args.model or body.get("model")
    return ask


def record():
    key = ""
    if args.key_file:
        key = pathlib.Path(args.key_file).read_text(encoding="utf-8").strip()
    elif args.api == "foxburrow":
        cfg = configparser.ConfigParser(strict=False, interpolation=None)
        cfg.read(args.ini)
        key = cfg.get("llm", "api_key", fallback="")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    route = "/api/v1/llm/tokenize" if args.api == "foxburrow" else "/tokenize"
    errors = 0
    with open(args.record, "w", encoding="utf-8") as out:
        for i, body in enumerate(bodies):
            req = urllib.request.Request(args.server + route, data=json.dumps(request_of(body, args.api)).encode(),
                                         headers=headers)
            entry = {"request": i, "body": body_hash(body)}
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    answer = json.load(r)
                if not isinstance(answer.get("tokens"), list) or not answer["tokens"]:
                    raise ValueError(f"no tokens in the answer: {json.dumps(answer)[:200]}")
                entry["tokens"] = answer["tokens"]
                if answer.get("token_strs"):
                    entry["token_strs"] = answer["token_strs"]
            except urllib.error.HTTPError as e:
                entry["error"] = f"HTTP {e.code}: {e.read()[:300]!r}"
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {e}"
            errors += "error" in entry
            out.write(json.dumps(entry) + "\n")
            out.flush()
            print(f"request {i}: {entry.get('error') or str(len(entry['tokens'])) + ' tokens'}", flush=True)
    print(f"{len(bodies)} bodies tokenized, {errors} failed")
    return 1 if errors else 0


def load(path):
    return {e["request"]: e for e in (json.loads(line) for line in open(path, encoding="utf-8") if line.strip())}


def compare():
    a, b = load(args.a), load(args.b)
    same = differ = failed = designed = 0
    for i, body in enumerate(bodies):
        ea, eb = a.get(i), b.get(i)
        if not ea or not eb or "error" in ea or "error" in eb:
            failed += 1
            print(f"request {i}: not compared ({(ea or {}).get('error', 'missing')} / {(eb or {}).get('error', 'missing')})")
            continue
        if ea.get("body") != body_hash(body) or eb.get("body") != body_hash(body):
            failed += 1
            print(f"request {i}: not compared (a recording of another body)")
            continue
        ta, tb = ea["tokens"], eb["tokens"]
        if ta == tb:
            same += 1
            continue
        why = by_design(body, special_tokens())
        if why:
            designed += 1
            print(f"request {i}: differs by design ({why}): {len(ta)} vs {len(tb)} tokens")
            continue
        differ += 1
        k = next((j for j in range(min(len(ta), len(tb))) if ta[j] != tb[j]), min(len(ta), len(tb)))
        side, strs = ("b", eb["token_strs"]) if eb.get("token_strs") else ("a", ea.get("token_strs") or [])
        around = strs[max(0, k - 4):k + 4] if strs else []
        print(f"request {i}: {len(ta)} vs {len(tb)} tokens, first difference at {k}: "
              f"a {ta[max(0, k - 4):k + 4]} vs b {tb[max(0, k - 4):k + 4]}"
              + (f" ({side}'s texts {around})" if around else ""))
    print(f"summary: {same} of {len(bodies)} identical, {differ} differ, {designed} differ by design "
          f"(images, special-token text), {failed} not compared")
    return 1 if differ or failed else 0


sys.exit(record() if args.record else compare())
