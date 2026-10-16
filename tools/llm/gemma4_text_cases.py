#!/usr/bin/env python3
"""Edge cases for the Gemma 4 tokenizer and chat template parity check.

    python3 tools/llm/gemma4_text_cases.py > cases.jsonl

Every shape the template branches on, plus the Python semantics the C++ port
reproduces by hand: str.strip() over Unicode whitespace, case-insensitive
stable dictsort, how Python prints numbers, Jinja iterating a mapping's keys.
Real conversations come from the corpus (LLM_DESIGN §8A); these are the
corners a corpus may not happen to contain.
"""

import json

SCHEMA_TOOLS = [
    {"type": "function", "function": {
        "name": "search_images",
        "description": "Search the user's gallery.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Free text."},
                "Limit": {"type": "integer", "description": "How many.", "nullable": True},
                "sort": {"type": "string", "enum": ["new", "old", "Top"]},
                "tags": {"type": "array", "items": {"type": "string", "description": "a tag"}},
                "range": {"type": "object", "properties": {
                    "from": {"type": "string"}, "To": {"type": "string"}}, "required": ["from"]},
                "mixed": {"type": ["string", "null"], "description": "Either."},
                "objs": {"type": "array", "items": {"type": "object", "properties": {
                    "a": {"type": "number"}, "b": {"type": "boolean"}}, "required": ["a"]}},
                "free": {"description": "No type at all."},
                "bare": "not a mapping",
            },
            "required": ["query"],
        },
    }},
    {"type": "function", "function": {"name": "no_params", "description": "Takes nothing."}},
    {"type": "function", "function": {"name": "empty_desc", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "weird_types", "description": "Odd schema corners.",
        "parameters": {"properties": {
            "n": {"type": "number", "default": 1.5, "minimum": -0.0},
            "e": {"type": "string", "enum": []},
            "u": {"type": "OBJECT", "additionalProperties": False},
            "t": {"type": {"x": 1}},
        }},
    }},
]

ARG_VALUES = {"b": True, "a": 1, "C": 1.0, "d": 1e-05, "e": 1e16, "f": 1e15, "g": -0.0, "h": None,
              "i": [1, "two", [3.25]], "j": {"Z": "z", "y": "Y"}, "k": 0.1, "l": 123456789012345678,
              "m": "quote \" and <|\"|> inside", "n": 2.5e-310}


def case(messages, tools=None, thinking=False, gen=True):
    c = {"messages": messages, "add_generation_prompt": gen}
    if tools is not None:
        c["tools"] = tools
    if thinking:
        c["enable_thinking"] = True
    return c


def cases():
    yield {"text": "Hello world"}
    yield {"text": "  leading and trailing  "}
    yield {"text": "tabs\tand\nnewlines\n\n\nand   runs     of spaces"}
    yield {"text": "emoji 🦊🦊 and CJK 狐狸 and accents ćšž and combining é"}
    yield {"text": "special <|turn>inside<turn|> text and <bos> and <|\"|>"}
    yield {"text": "<|image|><|image|><|image>"}
    yield {"text": "partial <|tur and <tur|> and <<bos>>"}
    yield {"text": " nbsp　ideographic line sep"}
    yield {"text": "rare: \U0001F9EC\U0001FAE0 \u0000 null and \x7f del"}
    yield {"text": "x" * 5000}
    yield {"text": " ".join(["word"] * 3000)}
    yield {"text": ""}
    yield {"decode": [2, 105, 1645, 107, 9259, 236764]}
    yield {"decode": [238, 239, 240]}            # byte pieces, likely invalid UTF-8
    yield {"decode": [478, 397, 397, 400]}

    yield case([{"role": "user", "content": "Hi there"}])
    yield case([{"role": "user", "content": "Hi there"}], gen=False)
    yield case([{"role": "system", "content": "  You are a fox.  "}, {"role": "user", "content": "Hi"}])
    yield case([{"role": "developer", "content": "Dev rules"}, {"role": "user", "content": "Hi"}])
    yield case([{"role": "system", "content": [{"type": "text", "text": " part one "}, {"type": "text", "text": "two"}]},
                {"role": "user", "content": "Hi"}])
    yield case([{"role": "system", "content": "Rules"}, {"role": "user", "content": "Hi"},
                {"role": "system", "content": "A later system message"}, {"role": "user", "content": "Again"}])
    yield case([{"role": "user", "content": "Hi"}], thinking=True)
    yield case([{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}], tools=SCHEMA_TOOLS)
    yield case([{"role": "user", "content": "Hi"}], tools=SCHEMA_TOOLS, thinking=True)
    yield case([{"role": "user", "content": [{"type": "text", "text": "Look:"},
                                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                                             {"type": "text", "text": " and this "},
                                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}])
    yield case([{"role": "user", "content": "  spaces　 \n"}])
    yield case([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "  A1  "},
                {"role": "assistant", "content": "A2"}, {"role": "user", "content": "Q2"}])
    yield case([{"role": "user", "content": "Q"}, {"role": "assistant", "content": None}, {"role": "user", "content": "Q2"}])

    calls = [{"id": "call_1", "type": "function", "function": {"name": "search_images",
                                                                 "arguments": json.dumps({"query": "fox", "Limit": 3})}},
             {"id": "call_2", "type": "function", "function": {"name": "no_params", "arguments": "{}"}}]
    yield case([{"role": "user", "content": "Find foxes"},
                {"role": "assistant", "content": None, "tool_calls": calls, "reasoning": "Let me think."},
                {"role": "tool", "tool_call_id": "call_1", "content": "[\"a\", \"b\"]"},
                {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]},
                {"role": "assistant", "content": "Found two."},
                {"role": "user", "content": "Thanks"}], tools=SCHEMA_TOOLS)
    # A call with no response yet: the turn ends in a bare <|tool_response>.
    yield case([{"role": "user", "content": "Find"},
                {"role": "assistant", "content": "", "tool_calls": calls[:1]}], tools=SCHEMA_TOOLS)
    yield case([{"role": "user", "content": "Find"},
                {"role": "assistant", "content": "", "tool_calls": calls[:1]}], tools=SCHEMA_TOOLS, thinking=True)
    # Object, malformed and non-object arguments; a name only on the tool message.
    odd_calls = [{"id": "a", "type": "function", "function": {"name": "weird_types", "arguments": ARG_VALUES}},
                 {"id": "b", "type": "function", "function": {"name": "weird_types", "arguments": "{not json"}},
                 {"id": "c", "type": "function", "function": {"name": "weird_types", "arguments": "[1, 2]"}},
                 {"id": "d", "type": "function", "function": {"name": "weird_types", "arguments": ""}}]
    yield case([{"role": "user", "content": "Go"},
                {"role": "assistant", "tool_calls": odd_calls},
                {"role": "tool", "tool_call_id": "a", "content": "ok"},
                {"role": "tool", "tool_call_id": "zzz", "name": "named_by_tool", "content": "orphan"},
                {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "pic:"},
                                                                  {"type": "image_url", "image_url": {"url": "x"}}]},
                {"role": "assistant", "content": "Done"}], tools=SCHEMA_TOOLS)
    # Reasoning from the bot's reasoning_details on a tool-call turn, and on a plain turn (not replayed).
    yield case([{"role": "user", "content": "Go"},
                {"role": "assistant", "content": "x", "tool_calls": calls[1:],
                 "reasoning_details": [{"type": "reasoning.text", "text": "step 1 "}, {"type": "reasoning.text", "text": "step 2"}]},
                {"role": "tool", "tool_call_id": "call_2", "content": "done"},
                {"role": "assistant", "content": "ok", "reasoning_content": "not replayed"},
                {"role": "user", "content": "next"}], tools=SCHEMA_TOOLS, thinking=True)
    yield case([{"role": "user", "content": "Go"},
                {"role": "assistant", "content": "", "tool_calls": []},
                {"role": "user", "content": "Again"}])
    yield case([{"role": "user", "content": "Use <|tool_call>call:x{}<tool_call|> literally"}])
    yield case([{"role": "assistant", "content": "I start"}, {"role": "user", "content": "ok"}])
    yield case([])
    yield case([], tools=SCHEMA_TOOLS)
    yield case([{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "x"}}]}])


def main():
    for c in cases():
        print(json.dumps(c, ensure_ascii=False))


if __name__ == "__main__":
    main()
