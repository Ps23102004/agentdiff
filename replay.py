"""Lockstep replay: for each turn in trace A, send model B the exact same
`messages` + `tools` A saw at that point in the conversation, and record
what B decides. B's own output is NEVER fed forward into the next turn's
context and NEVER executed -- turn i+1's context always comes from A's real
trajectory, not from anything B produced. That is the whole of "lockstep":
it isolates each decision so B is judged against the identical situation A
faced, not against a B-authored counterfactual future.

Talks to Ollama's native /api/chat (not the OpenAI/Anthropic-compat routes)
because tool-call arguments come back as already-parsed dicts there, which
is materially more reliable for small local models than the OpenAI-compat
endpoint (observed directly: llama3.2:1b via /v1/chat/completions emitted
invalid-JSON text instead of a structured tool call; the same prompt via
/api/chat returned a clean parsed tool_calls entry).

One model loaded at a time is enforced by construction, not by a scheduler:
replay talks to exactly one model (B) and issues one HTTP call at a time, so
there is never a moment two different models are being asked to load. If you
also just recorded A live via the proxy against a different model, Ollama's
own OLLAMA_MAX_LOADED_MODELS=1 evicts it the moment B's first request lands.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

from formats import loads_defensive
from trace import Trace, Turn, new_trace

DEFAULT_HOST = "http://127.0.0.1:11434"


def quirks_for(model: str) -> dict:
    """Known Ollama/model-family gotchas, applied to every replay call.
    gemma4:* returns an empty response 100% of the time without think:false
    (HTTP 200, no error -- silent failure). The 35b-a3b reasoning model also
    needs temperature 0 or it reasons in circles for 1000+s producing nothing.
    """
    opts: dict = {}
    if model.startswith("gemma4"):
        opts["think"] = False
    if "35b-a3b" in model:
        opts["think"] = False
        opts["temperature"] = 0
    return opts


def _to_ollama_messages(messages: list) -> list:
    """Trace messages are Anthropic wire format (content = a list of
    text/tool_use/tool_result blocks) when they came from the proxy or the
    Claude Code importer, or already OpenAI/Ollama-native (content = a plain
    string, tool_calls as a sibling field) when they came from an
    openai_log/raw_dump import. Ollama's /api/chat Go struct requires
    `content` to be a STRING -- sending it an array 400s outright
    ("cannot unmarshal array into Go struct field ... of type string",
    confirmed against a real local server, not assumed from docs). Normalize
    either shape into what /api/chat actually accepts."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")

        if isinstance(content, str):
            msg = {"role": role, "content": content}
            if m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
            out.append(msg)
            continue

        if isinstance(content, list):
            text_parts, tool_calls, tool_result_msgs = [], [], []
            for b in content:
                if not isinstance(b, dict):
                    continue
                btype = b.get("type")
                if btype == "text":
                    text_parts.append(b.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append({"function": {"name": b.get("name"), "arguments": b.get("input", {})}})
                elif btype == "tool_result":
                    c = b.get("content")
                    if isinstance(c, list):
                        c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                    tool_result_msgs.append({"role": "tool", "content": "" if c is None else str(c)})
                # "thinking" blocks intentionally dropped: not portable, not needed for replay
            if tool_result_msgs:
                out.extend(tool_result_msgs)
                continue
            msg = {"role": role, "content": "".join(text_parts)}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            out.append(msg)
            continue

        out.append({"role": role, "content": "" if content is None else json.dumps(content)})
    return out


def _strip_tool_schema_extras(tools: list) -> list:
    """Trace tools may carry Anthropic-shaped {name, description, input_schema}
    or OpenAI-shaped {type:function, function:{...}}; Ollama's /api/chat wants
    the OpenAI function-calling shape. Normalize defensively either way."""
    out = []
    for t in tools or []:
        if "function" in t:
            out.append(t)
        else:
            out.append({"type": "function", "function": {
                "name": t.get("name"), "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            }})
    return out


def _call_ollama_chat(host: str, model: str, messages: list, tools: list, timeout: float) -> dict:
    body = {"model": model, "messages": _to_ollama_messages(messages), "stream": False}
    if tools:
        body["tools"] = _strip_tool_schema_extras(tools)
    quirks = quirks_for(model)
    if "think" in quirks:
        body["think"] = quirks.pop("think")
    if quirks:
        body["options"] = quirks
    req = urllib.request.Request(
        f"{host}/api/chat", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _parse_ollama_chat(resp: dict) -> dict:
    msg = resp.get("message") or {}
    text = msg.get("content") or ""
    raw_calls = msg.get("tool_calls") or []
    tool_calls, malformed, reason = [], False, None
    for tc in raw_calls:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            parsed = loads_defensive(args)
            if parsed is None:
                malformed, reason = True, f"unparseable tool_call arguments for {fn.get('name')!r}"
                parsed = {}
            args = parsed
        tool_calls.append({"id": tc.get("id"), "name": fn.get("name"), "input": args})
    if not text and not tool_calls:
        malformed, reason = True, "empty response (check model needs think:false in replay.quirks_for)"
    usage = {"input_tokens": resp.get("prompt_eval_count", 0), "output_tokens": resp.get("eval_count", 0)}
    stop_reason = "tool_use" if tool_calls else ("end_turn" if resp.get("done") else None)
    return {"text": text, "tool_calls": tool_calls, "usage": usage, "stop_reason": stop_reason,
            "malformed": malformed, "malformed_reason": reason}


def replay(trace_a: Trace, model_b: str, host: str = DEFAULT_HOST, timeout: float = 300.0,
           max_turns: int | None = None) -> Trace:
    source_model = trace_a.meta.get("model") or (trace_a.turns[0].model_choice if trace_a.turns else None)
    trace_b = new_trace("replay", replayed_model=model_b, source_trace_model=source_model)
    turns_to_run = trace_a.turns[:max_turns] if max_turns else trace_a.turns
    for a_turn in turns_to_run:
        t0 = time.time()
        try:
            resp = _call_ollama_chat(host, model_b, a_turn.messages, a_turn.tools, timeout)
            parsed = _parse_ollama_chat(resp)
            raw = resp if parsed["malformed"] else None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            parsed = {"text": "", "tool_calls": [], "usage": {}, "stop_reason": None,
                      "malformed": True, "malformed_reason": f"request failed: {e}"}
            raw = None
        latency_ms = (time.time() - t0) * 1000

        trace_b.turns.append(Turn(
            index=a_turn.index, messages=a_turn.messages, tools=a_turn.tools,
            model_choice=model_b, tool_calls=parsed["tool_calls"], text=parsed["text"],
            stop_reason=parsed["stop_reason"], usage=parsed["usage"], latency_ms=latency_ms,
            malformed=parsed["malformed"], malformed_reason=parsed["malformed_reason"], raw=raw,
        ))
        status = "MALFORMED: " + parsed["malformed_reason"] if parsed["malformed"] else "ok"
        print(f"[replay] turn {a_turn.index}: model={model_b!r} "
              f"tool_calls={[t['name'] for t in parsed['tool_calls']]} ({latency_ms:.0f}ms) {status}")
    return trace_b


def main():
    ap = argparse.ArgumentParser(description="Lockstep-replay a recorded trace against a different model.")
    ap.add_argument("--trace", required=True, help="path to trace A (source of truth for context)")
    ap.add_argument("--model", required=True, help="Ollama model name to replay as B")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()

    trace_a = Trace.load(args.trace)
    if not trace_a.turns:
        raise SystemExit(f"{args.trace}: no turns to replay")
    trace_b = replay(trace_a, args.model, host=args.host, timeout=args.timeout, max_turns=args.max_turns)
    trace_b.meta["source_trace_path"] = args.trace
    trace_b.save(args.out)
    n_malformed = sum(1 for t in trace_b.turns if t.malformed)
    print(f"\n[replay] {len(trace_b.turns)} turn(s) replayed as {args.model!r} -> {args.out} "
          f"({n_malformed} malformed)")


def _demo() -> None:
    anthropic_style = [
        {"role": "user", "content": "read config.txt"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "config.txt"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "debug=true"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "debug is on"}]},
    ]
    converted = _to_ollama_messages(anthropic_style)
    assert all(isinstance(m["content"], str) for m in converted), converted
    assert converted[1]["tool_calls"][0]["function"]["name"] == "read_file"
    assert converted[1]["tool_calls"][0]["function"]["arguments"] == {"path": "config.txt"}
    assert converted[2] == {"role": "tool", "content": "debug=true"}
    assert converted[3]["content"] == "debug is on"

    openai_style = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {"x": 1}}}]},
    ]
    converted2 = _to_ollama_messages(openai_style)
    assert converted2[1]["tool_calls"] == [{"id": "1", "function": {"name": "f", "arguments": {"x": 1}}}]

    assert quirks_for("gemma4:e4b-mlx") == {"think": False}
    assert quirks_for("ornith:1.5-9b-mlx") == {}
    assert quirks_for("ornith:1.5-35b-a3b-gguf") == {"think": False, "temperature": 0}
    print("replay.py demo OK")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        _demo()
