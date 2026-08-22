"""Import a Claude Code session JSONL (~/.claude/projects/*/*.jsonl) into a Trace.

Schema notes (from inspecting real session files on this machine -- not
guessed): each line is one JSON object with a `type`. Only `user` and
`assistant` carry conversation content; everything else (`attachment`,
`system`, `mode`, `permission-mode`, `last-prompt`, `ai-title`,
`file-history-*`) is session bookkeeping and is skipped.

The file is a tree, not a list: entries link via `parentUuid`, and edits/
retries/sidechains leave abandoned branches sitting in the file. A
`last-prompt` entry's `leafUuid` names the true tip of the live conversation,
so we walk parentUuid backward from there to reconstruct the actual mainline
-- not just read the file top to bottom.

One assistant *API turn* is often split across several consecutive JSONL
lines that share the same `message.id` (e.g. a `thinking` block flushed as
its own line, then a `tool_use` block as the next). Those are merged back
into a single Turn.

Claude Code logs responses, not request payloads, so full tool JSON schemas
(what was registered for that turn) aren't recoverable -- only tool *names*
used anywhere in the session are known. `tools` on each Turn is populated
with a permissive placeholder schema per known name; this is flagged in
`trace.meta["tool_schema_fidelity"]`, not left silently wrong.
"""
from __future__ import annotations

import datetime
import json

from trace import Trace, Turn, new_trace


def _parse_ts(ts: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _read_jsonl(path: str) -> list:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # tolerate a truncated last line from a still-open session
    return out


def _mainline_chain(entries: list) -> list:
    by_uuid = {e["uuid"]: e for e in entries if "uuid" in e}
    leaf_uuid = None
    for e in entries:
        if e.get("type") == "last-prompt":
            leaf_uuid = e.get("leafUuid")

    cur = by_uuid.get(leaf_uuid) if leaf_uuid else None
    if cur is None:
        candidates = [e for e in entries if e.get("type") in ("user", "assistant")]
        cur = candidates[-1] if candidates else None

    chain, seen = [], set()
    while cur is not None and cur.get("uuid") not in seen:
        seen.add(cur.get("uuid"))
        chain.append(cur)
        parent = cur.get("parentUuid")
        cur = by_uuid.get(parent) if parent else None
    chain.reverse()
    return chain


def import_session(path: str) -> Trace:
    entries = _read_jsonl(path)
    chain = _mainline_chain(entries)

    trace = new_trace("import:claude_code", session=path)
    trace.meta["tool_schema_fidelity"] = (
        "name-only: Claude Code JSONL logs responses, not request payloads, "
        "so real tool input_schemas are unrecoverable"
    )
    history: list = []
    known_tools: set = set()
    turns: list = []
    prev_ts = None

    i, n = 0, len(chain)
    while i < n:
        entry = chain[i]
        etype = entry.get("type")

        if etype != "assistant":
            if etype == "user":
                content = entry.get("message", {}).get("content")
                history.append({"role": "user", "content": content})
                prev_ts = entry.get("timestamp") or prev_ts
            i += 1
            continue

        msg_id = entry.get("message", {}).get("id")
        group = [entry]
        j = i + 1
        while j < n and chain[j].get("type") == "assistant" and chain[j].get("message", {}).get("id") == msg_id:
            group.append(chain[j])
            j += 1

        content_blocks = []
        for g in group:
            content_blocks.extend(g.get("message", {}).get("content") or [])
        text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
        tool_calls = [{"id": b.get("id"), "name": b.get("name"), "input": b.get("input", {})}
                      for b in content_blocks if b.get("type") == "tool_use"]
        for tc in tool_calls:
            if tc["name"]:
                known_tools.add(tc["name"])

        last_msg = group[-1].get("message", {})
        usage_raw = last_msg.get("usage") or {}
        usage = {
            "input_tokens": (usage_raw.get("input_tokens", 0) + usage_raw.get("cache_read_input_tokens", 0)
                              + usage_raw.get("cache_creation_input_tokens", 0)),
            "output_tokens": usage_raw.get("output_tokens", 0),
        }
        ts = group[-1].get("timestamp")
        latency_ms = None
        if ts and prev_ts:
            try:
                latency_ms = (_parse_ts(ts) - _parse_ts(prev_ts)).total_seconds() * 1000
            except ValueError:
                latency_ms = None

        tools = [{
            "name": name,
            "description": "(schema unavailable -- see trace.meta.tool_schema_fidelity)",
            "input_schema": {"type": "object", "properties": {}, "additionalProperties": True},
        } for name in sorted(known_tools)]

        turn = Turn(
            index=len(turns),
            messages=[dict(m) for m in history],
            tools=tools,
            model_choice=last_msg.get("model", ""),
            tool_calls=tool_calls,
            text=text,
            stop_reason=last_msg.get("stop_reason"),
            usage=usage,
            latency_ms=latency_ms,
        )
        turns.append(turn)
        history.append({"role": "assistant", "content": content_blocks})
        prev_ts = ts
        i = j

        if tool_calls and i < n and chain[i].get("type") == "user":
            nxt = chain[i]
            nc = nxt.get("message", {}).get("content")
            if isinstance(nc, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in nc):
                turn.tool_results = [
                    {"tool_use_id": b.get("tool_use_id"), "content": b.get("content"), "is_error": bool(b.get("is_error"))}
                    for b in nc if isinstance(b, dict) and b.get("type") == "tool_result"
                ]
                history.append({"role": "user", "content": nc})
                prev_ts = nxt.get("timestamp") or prev_ts
                i += 1

    trace.turns = turns
    return trace


def _demo() -> None:
    import os
    import tempfile

    lines = [
        {"type": "last-prompt", "leafUuid": "u4", "sessionId": "s"},
        {"type": "user", "uuid": "u1", "parentUuid": None, "timestamp": "2026-01-01T00:00:00Z",
         "message": {"role": "user", "content": "read the config file"}},
        {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "timestamp": "2026-01-01T00:00:01Z",
         "message": {"id": "m1", "model": "claude-x", "content": [{"type": "thinking", "thinking": ""}],
                     "stop_reason": "tool_use", "usage": {"input_tokens": 2, "output_tokens": 5}}},
        {"type": "assistant", "uuid": "a2", "parentUuid": "a1", "timestamp": "2026-01-01T00:00:02Z",
         "message": {"id": "m1", "model": "claude-x",
                     "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/x.yml"}}],
                     "stop_reason": "tool_use", "usage": {"input_tokens": 2, "output_tokens": 5}}},
        {"type": "user", "uuid": "u3", "parentUuid": "a2", "timestamp": "2026-01-01T00:00:03Z",
         "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "key: val"}]}},
        {"type": "assistant", "uuid": "u4", "parentUuid": "u3", "timestamp": "2026-01-01T00:00:04Z",
         "message": {"id": "m2", "model": "claude-x", "content": [{"type": "text", "text": "The config sets key=val."}],
                     "stop_reason": "end_turn", "usage": {"input_tokens": 20, "output_tokens": 8}}},
        # abandoned sidechain branch that should NOT show up in the mainline
        {"type": "assistant", "uuid": "dead1", "parentUuid": "u1", "isSidechain": True, "timestamp": "2026-01-01T00:00:01Z",
         "message": {"id": "dead", "model": "claude-x", "content": [{"type": "text", "text": "abandoned"}]}},
    ]
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for l in lines:
            f.write(json.dumps(l) + "\n")
    try:
        trace = import_session(path)
        assert len(trace.turns) == 2, trace.turns
        assert trace.turns[0].tool_calls == [{"id": "t1", "name": "Read", "input": {"file_path": "/x.yml"}}]
        assert trace.turns[0].messages == [{"role": "user", "content": "read the config file"}]
        assert trace.turns[1].messages[-1]["role"] == "user"  # tool_result folded into history
        assert trace.turns[1].text == "The config sets key=val."
        assert trace.turns[0].tool_results[0]["content"] == "key: val"
        assert not any("dead" in json.dumps(t.to_dict()) for t in trace.turns)
        assert trace.turns[1].latency_ms is not None and trace.turns[1].latency_ms > 0
        print("importers/claude_code.py demo OK")
    finally:
        os.remove(path)


if __name__ == "__main__":
    _demo()
