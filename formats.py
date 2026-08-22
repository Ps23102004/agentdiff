"""Shared Anthropic-/OpenAI-shaped response parsing.

One place for "turn a /v1/messages or /v1/chat/completions response (streamed
or not) into normalized {text, tool_calls, stop_reason, usage, malformed}" so
proxy.py, replay.py and the importers don't each reinvent it. Verified against
a real local Ollama server (both endpoints, streaming and non-streaming,
tool_use and plain text) -- not guessed from docs.
"""
from __future__ import annotations

import json
import re

_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def strip_json_fences(s: str) -> str:
    """Small models wrap JSON in ```json fences even when asked not to."""
    return _JSON_FENCE.sub("", s).strip()


def loads_defensive(s: str):
    """json.loads that tolerates ```fences``` and surrounding prose. Returns
    None (never raises) on failure -- callers must treat that as malformed."""
    if not isinstance(s, str):
        return s
    for candidate in (s, strip_json_fences(s)):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    # last resort: grab the first {...} or [...] span
    m = re.search(r"[\{\[].*[\}\]]", s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, TypeError):
            pass
    return None


class Parsed:
    __slots__ = ("text", "tool_calls", "stop_reason", "usage", "malformed", "malformed_reason", "raw")

    def __init__(self, text="", tool_calls=None, stop_reason=None, usage=None,
                 malformed=False, malformed_reason=None, raw=None):
        self.text = text
        self.tool_calls = tool_calls or []
        self.stop_reason = stop_reason
        self.usage = usage or {}
        self.malformed = malformed
        self.malformed_reason = malformed_reason
        self.raw = raw

    def as_dict(self) -> dict:
        return {
            "text": self.text, "tool_calls": self.tool_calls, "stop_reason": self.stop_reason,
            "usage": self.usage, "malformed": self.malformed, "malformed_reason": self.malformed_reason,
        }


# ---------------------------------------------------------------- Anthropic

def parse_anthropic_response(resp: dict) -> Parsed:
    if not isinstance(resp, dict) or "content" not in resp:
        return Parsed(malformed=True, malformed_reason="not an Anthropic message object", raw=resp)
    text_parts, tool_calls = [], []
    for block in resp.get("content") or []:
        btype = block.get("type")
        if btype == "text":
            text_parts.append(block.get("text", ""))
        elif btype == "tool_use":
            tool_calls.append({"id": block.get("id"), "name": block.get("name"), "input": block.get("input", {})})
        # "thinking" blocks intentionally dropped: not portable across models/providers
    usage = resp.get("usage") or {}
    text = "".join(text_parts)
    malformed = not text and not tool_calls and resp.get("stop_reason") not in (None,)
    return Parsed(
        text=text, tool_calls=tool_calls, stop_reason=resp.get("stop_reason"),
        usage={"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)},
        malformed=malformed, malformed_reason="empty content with no tool call" if malformed else None,
        raw=resp,
    )


def parse_anthropic_sse(raw_text: str) -> dict:
    """Reassemble an Anthropic `event:`/`data:` SSE stream into a single
    response dict shaped like the non-streaming API, so downstream code
    (parse_anthropic_response) doesn't need to know streaming happened."""
    message: dict = {"type": "message", "role": "assistant", "content": [], "usage": {}}
    blocks: dict[int, dict] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            evt = json.loads(payload)
        except json.JSONDecodeError:
            continue
        etype = evt.get("type")
        if etype == "message_start":
            msg = evt.get("message", {})
            message["id"] = msg.get("id")
            message["model"] = msg.get("model")
            message["usage"].update(msg.get("usage", {}))
        elif etype == "content_block_start":
            blocks[evt["index"]] = dict(evt.get("content_block", {}))
            blocks[evt["index"]].setdefault("text", "")
            blocks[evt["index"]].setdefault("_json_buf", "")
        elif etype == "content_block_delta":
            idx = evt["index"]
            block = blocks.setdefault(idx, {"type": "text", "text": "", "_json_buf": ""})
            delta = evt.get("delta", {})
            if delta.get("type") == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
            elif delta.get("type") == "input_json_delta":
                block["_json_buf"] = block.get("_json_buf", "") + delta.get("partial_json", "")
        elif etype == "message_delta":
            message["stop_reason"] = evt.get("delta", {}).get("stop_reason")
            message["usage"].update(evt.get("usage", {}))
    for idx in sorted(blocks):
        block = blocks[idx]
        if block.get("type") == "tool_use":
            block["input"] = loads_defensive(block.get("_json_buf", "") or "{}") or {}
        block.pop("_json_buf", None)
        message["content"].append(block)
    return message


# ------------------------------------------------------------------ OpenAI

def parse_openai_response(resp: dict) -> Parsed:
    if not isinstance(resp, dict) or "choices" not in resp:
        return Parsed(malformed=True, malformed_reason="not an OpenAI chat.completion object", raw=resp)
    choices = resp.get("choices") or []
    if not choices:
        return Parsed(malformed=True, malformed_reason="no choices in response", raw=resp)
    msg = choices[0].get("message", {}) or {}
    text = msg.get("content") or ""
    raw_tool_calls = msg.get("tool_calls") or []
    tool_calls = []
    malformed, reason = False, None
    for tc in raw_tool_calls:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            parsed_args = loads_defensive(args)
            if parsed_args is None:
                malformed, reason = True, f"unparseable tool_call arguments for {fn.get('name')!r}"
                parsed_args = {}
            args = parsed_args
        tool_calls.append({"id": tc.get("id"), "name": fn.get("name"), "input": args})
    # models that don't support structured tool_calls sometimes dump a tool
    # invocation as raw (often invalid) JSON straight into `content`.
    if not tool_calls and text.strip().startswith("{") and '"name"' in text:
        malformed, reason = True, "tool-call-shaped text in content instead of structured tool_calls"
    usage = resp.get("usage") or {}
    return Parsed(
        text=text, tool_calls=tool_calls,
        stop_reason=choices[0].get("finish_reason"),
        usage={"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
        malformed=malformed, malformed_reason=reason, raw=resp,
    )


def parse_openai_sse(raw_text: str) -> dict:
    """Reassemble an OpenAI `data: {...}` SSE stream into one chat.completion dict."""
    resp = {"choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": None}],
            "usage": {}}
    tool_calls: dict[int, dict] = {}
    text_parts = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            resp["usage"] = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta", {}) or {}
        if choices[0].get("finish_reason"):
            resp["choices"][0]["finish_reason"] = choices[0]["finish_reason"]
        if delta.get("content"):
            text_parts.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            idx = tc.get("index", 0)
            slot = tool_calls.setdefault(idx, {"id": None, "type": "function",
                                                "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function", {}) or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]
    resp["choices"][0]["message"]["content"] = "".join(text_parts)
    if tool_calls:
        resp["choices"][0]["message"]["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    return resp


def _demo() -> None:
    assert strip_json_fences("```json\n{\"a\":1}\n```") == '{"a":1}'
    assert loads_defensive("prose {\"a\": 1} more prose") == {"a": 1}
    assert loads_defensive("not json at all") is None

    p = parse_anthropic_response({"content": [{"type": "text", "text": "hi"}],
                                   "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}})
    assert p.text == "hi" and not p.malformed

    p2 = parse_openai_response({"choices": [{"message": {"content": "",
        "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{\"x\":1}"}}]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
    assert p2.tool_calls == [{"id": "1", "name": "f", "input": {"x": 1}}] and not p2.malformed

    p3 = parse_openai_response({"choices": [{"message": {"content": '{"name": get_weather,"parameters": {}}'},
                                              "finish_reason": "stop"}]})
    assert p3.malformed  # real observed Ollama/llama3.2:1b failure mode

    sse = ('event: message_start\ndata: {"type":"message_start","message":{"id":"m1","usage":{"input_tokens":4}}}\n\n'
           'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
           'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
           'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n')
    reassembled = parse_anthropic_sse(sse)
    p4 = parse_anthropic_response(reassembled)
    assert p4.text == "hi" and p4.stop_reason == "end_turn"

    osse = ('data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"a"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"b"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
            'data: [DONE]\n\n')
    oresp = parse_openai_sse(osse)
    p5 = parse_openai_response(oresp)
    assert p5.text == "ab" and p5.usage["output_tokens"] == 2
    print("formats.py demo OK")


if __name__ == "__main__":
    _demo()
