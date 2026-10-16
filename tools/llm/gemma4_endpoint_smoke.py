#!/usr/bin/env python3
"""Smoke test of a burrow's /api/v1/llm endpoint, through its real HTTP API.

    python3 tools/llm/gemma4_endpoint_smoke.py http://127.0.0.1:15888 conf/foxburrow.ini

The key is read from the INI's [llm] api_key, never printed. Exercises the
model list, tokenize, a plain chat, a streamed chat (time to first token and
tokens per second), a tool call, thinking on, and the refusals for a missing
key and an unknown model.
"""

import configparser
import json
import sys
import time
import urllib.error
import urllib.request


def call(base, key, path, body=None, stream=False):
    req = urllib.request.Request(base + "/api/v1/llm/" + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    if stream:
        return resp.status, resp
    return resp.status, json.loads(resp.read())


def main():
    base, ini = sys.argv[1], sys.argv[2]
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(ini)
    key, model = cfg["llm"]["api_key"], cfg["llm"]["name"]
    ok = True

    def check(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what, flush=True)
        ok = ok and cond

    status, body = call(base, "", "models")
    check(status == 401, f"no key -> 401 (got {status})")
    status, body = call(base, key, "models")
    check(status == 200 and body["data"][0]["id"] == model, f"models lists {model}")

    msgs = [{"role": "user", "content": "Hi! Who are you? Answer in one sentence."}]
    status, body = call(base, key, "tokenize", {"model": model, "messages": msgs})
    check(status == 200 and body["count"] > 0, f"tokenize: {body.get('count')} tokens")

    status, body = call(base, key, "chat/completions", {"model": "nope", "messages": msgs})
    check(status == 404, f"unknown model -> 404 (got {status})")

    t0 = time.time()
    status, body = call(base, key, "chat/completions", {"model": model, "messages": msgs, "max_tokens": 64, "temperature": 0})
    dt = time.time() - t0
    text = body["choices"][0]["message"]["content"] if status == 200 else body
    check(status == 200 and isinstance(text, str) and text, f"chat ({dt:.1f} s): {str(text)[:120]!r}")
    if status == 200:
        u = body["usage"]
        print(f"     usage: prompt {u['prompt_tokens']} (cached {u['prompt_tokens_details']['cached_tokens']}), "
              f"completion {u['completion_tokens']}, finish {body['choices'][0]['finish_reason']}")

    t0 = time.time()
    first, chunks, text = None, 0, ""
    status, resp = call(base, key, "chat/completions",
                        {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 200,
                         "messages": [{"role": "user", "content": "Write a short poem about autumn leaves."}]}, stream=True)
    usage = None
    if status == 200:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                piece = choice.get("delta", {}).get("content")
                if piece:
                    if first is None:
                        first = time.time() - t0
                    text += piece
                    chunks += 1
    dt = time.time() - t0
    check(status == 200 and text and usage, f"stream: first token {first and round(first, 2)} s, {chunks} chunks")
    if usage:
        gen = usage["completion_tokens"]
        print(f"     {gen} tokens in {dt:.1f} s = {gen / max(dt - (first or 0), 1e-9):.1f} tok/s after the first")
        print("     " + text[:160].replace("\n", " | "))

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                              "required": ["city"]}}}]
    status, body = call(base, key, "chat/completions",
                        {"model": model, "tools": tools, "max_tokens": 128, "temperature": 0,
                         "messages": [{"role": "user", "content": "What's the weather in Paris right now?"}]})
    calls = body["choices"][0]["message"].get("tool_calls") if status == 200 else None
    check(status == 200 and calls and calls[0]["function"]["name"] == "get_weather"
          and json.loads(calls[0]["function"]["arguments"]).get("city"),
          f"tool call: {calls and calls[0]['function']}  finish {status == 200 and body['choices'][0]['finish_reason']}")

    status, body = call(base, key, "chat/completions",
                        {"model": model, "max_tokens": 3000, "temperature": 0, "reasoning": {"enabled": True},
                         "messages": [{"role": "user", "content": "Is 391 a prime number? Answer briefly."}]})
    msg = body["choices"][0]["message"] if status == 200 else {}
    check(status == 200 and msg.get("reasoning_content") and msg.get("content"),
          f"thinking: reasoning {len(msg.get('reasoning_content') or '')} chars "
          f"({body.get('usage', {}).get('completion_tokens_details', {}).get('reasoning_tokens')} tokens), "
          f"answer {str(msg.get('content'))[:100]!r}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
