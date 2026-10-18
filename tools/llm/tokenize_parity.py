"""Tokenizer and chat-template parity (LLM_DESIGN §8): the same chat bodies
tokenized by two servers, token for token.

Each body (one JSON line in --bodies, as the workload driver's --bodies or
the corpus builder's requests) is rendered by the server's own chat template
with the generation prompt, its tools, and thinking as the body asks
(OpenRouter's reasoning.enabled, else chat_template_kwargs.enable_thinking,
else off), and tokenized: foxburrow's /api/v1/llm/tokenize, vLLM's /tokenize.
Identical ids mean the tokenizer and the template agree for that body; the
first difference is printed with the ids around it (and vLLM's token texts
where it gave them).

    tokenize_parity.py --bodies FILE --record PATH --server URL [--api foxburrow|openai] [--key-file F]
                       [--ini INI] [--limit N]
    tokenize_parity.py --bodies FILE --a PATH --b PATH [--limit N]

Two servers that cannot run at once (one card): each is recorded alone,
then the two recordings compared. A foxburrow server's key comes from the
INI's [llm] api_key unless a key file is given."""
import argparse
import configparser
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
    """Whether the body asks for thinking, in the shapes the bot and vLLM clients send."""
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and "enabled" in reasoning:
        return bool(reasoning["enabled"])
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        return bool(kwargs["enable_thinking"])
    return False


def request_of(body, api):
    """The tokenize request for one chat body: its messages and tools, its thinking said explicitly."""
    ask = {"messages": body["messages"]}
    if body.get("tools"):
        ask["tools"] = body["tools"]
    if api == "foxburrow":
        ask["chat_template_kwargs"] = {"enable_thinking": thinking(body)}
    else:
        ask.update({"model": body.get("model"), "add_generation_prompt": True, "return_token_strs": True,
                    "chat_template_kwargs": {"enable_thinking": thinking(body)}})
    return ask


def record():
    if args.key_file:
        key = pathlib.Path(args.key_file).read_text(encoding="utf-8").strip()
    else:
        cfg = configparser.ConfigParser(strict=False, interpolation=None)
        cfg.read(args.ini)
        key = cfg["llm"]["api_key"] if cfg.has_section("llm") else ""
    route = "/api/v1/llm/tokenize" if args.api == "foxburrow" else "/tokenize"
    errors = 0
    with open(args.record, "w", encoding="utf-8") as out:
        for i, body in enumerate(bodies):
            req = urllib.request.Request(args.server + route, data=json.dumps(request_of(body, args.api)).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
            entry = {"request": i}
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    answer = json.load(r)
                entry["tokens"] = answer.get("tokens") or []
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
    same = differ = failed = 0
    for i in range(len(bodies)):
        ea, eb = a.get(i), b.get(i)
        if not ea or not eb or "error" in ea or "error" in eb:
            failed += 1
            print(f"request {i}: not compared ({(ea or {}).get('error', 'missing')} / {(eb or {}).get('error', 'missing')})")
            continue
        ta, tb = ea["tokens"], eb["tokens"]
        if ta == tb:
            same += 1
            continue
        differ += 1
        k = next((j for j in range(min(len(ta), len(tb))) if ta[j] != tb[j]), min(len(ta), len(tb)))
        strs = eb.get("token_strs") or ea.get("token_strs") or []
        around = strs[max(0, k - 4):k + 4] if strs else []
        print(f"request {i}: {len(ta)} vs {len(tb)} tokens, first difference at {k}: "
              f"{ta[max(0, k - 4):k + 4]} vs {tb[max(0, k - 4):k + 4]}" + (f" (texts {around})" if around else ""))
    print(f"summary: {same} of {len(bodies)} identical, {differ} differ, {failed} not compared")
    return 1 if differ or failed else 0


sys.exit(record() if args.record else compare())
