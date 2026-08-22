"""Generic escape hatch: import a JSON array or JSONL of
{"request": {...}, "response": {...}[, "latency_ms": ...]} pairs, one per
turn, auto-detecting Anthropic- vs OpenAI-shaped responses per pair (a dump
can be mixed). Unrecognized shapes become malformed turns rather than
crashing the import -- a partially-readable dump is more useful than none.
"""
from __future__ import annotations

import json

from formats import parse_anthropic_response, parse_openai_response
from trace import Trace, Turn, new_trace


def _detect_format(resp: dict) -> str:
    if isinstance(resp, dict) and "choices" in resp:
        return "openai"
    if isinstance(resp, dict) and "content" in resp:
        return "anthropic"
    return "unknown"


def _load_pairs(path: str) -> list:
    with open(path) as f:
        text = f.read().strip()
    if not text:
        return []
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _fold_system(req: dict) -> list:
    messages = list(req.get("messages") or [])
    system = req.get("system")
    if system:
        text = system if isinstance(system, str) else "".join(
            b.get("text", "") for b in system if isinstance(b, dict))
        messages = [{"role": "system", "content": text}] + messages
    return messages


def import_dump(path: str, fmt: str | None = None) -> Trace:
    pairs = _load_pairs(path)
    trace = new_trace("import:raw_dump", dump=path)
    turns = []
    for i, pair in enumerate(pairs):
        req = pair.get("request", {}) or {}
        resp = pair.get("response", {}) or {}
        this_fmt = fmt or _detect_format(resp)

        if this_fmt == "anthropic":
            parsed = parse_anthropic_response(resp)
            messages = _fold_system(req)
        elif this_fmt == "openai":
            parsed = parse_openai_response(resp)
            messages = list(req.get("messages") or [])
        else:
            parsed = None
            messages = []

        turns.append(Turn(
            index=i,
            messages=messages,
            tools=req.get("tools") or [],
            model_choice=req.get("model", ""),
            tool_calls=parsed.tool_calls if parsed else [],
            text=parsed.text if parsed else "",
            stop_reason=parsed.stop_reason if parsed else None,
            usage=parsed.usage if parsed else {},
            latency_ms=pair.get("latency_ms"),
            malformed=(parsed.malformed if parsed else True),
            malformed_reason=(parsed.malformed_reason if parsed
                               else f"unrecognized response shape (not Anthropic/OpenAI): keys={list(resp.keys())}"),
            raw=resp if (parsed is None or parsed.malformed) else None,
        ))
    trace.turns = turns
    return trace


def _demo() -> None:
    import os
    import tempfile

    pairs = [
        {"request": {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
         "response": {"content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn",
                      "usage": {"input_tokens": 1, "output_tokens": 1}},
         "latency_ms": 12.5},
        {"request": {"model": "m", "messages": [{"role": "user", "content": "weather?"}]},
         "response": {"choices": [{"message": {"content": "", "tool_calls": [
             {"id": "1", "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}}]},
             "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}},
        {"request": {"model": "m"}, "response": {"weird": "shape"}},
    ]
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    try:
        trace = import_dump(path)
        assert len(trace.turns) == 3
        assert trace.turns[0].text == "hello" and not trace.turns[0].malformed
        assert trace.turns[1].tool_calls[0]["input"] == {"city": "NYC"}
        assert trace.turns[2].malformed
        print("importers/raw_dump.py demo OK")
    finally:
        os.remove(path)


if __name__ == "__main__":
    _demo()
