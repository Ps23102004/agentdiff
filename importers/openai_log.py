"""Import an OpenAI-format request/response log: a JSON array or JSONL of
{"request": {...}, "response": {...}[, "latency_ms": ...]} pairs -- the same
shape agentdiff's own proxy records for /v1/chat/completions traffic, or
whatever a hand-rolled logging wrapper around the OpenAI SDK produced.
Thin wrapper over raw_dump with the format pinned to "openai" rather than
auto-detected.
"""
from __future__ import annotations

from importers.raw_dump import import_dump
from trace import Trace


def import_log(path: str) -> Trace:
    trace = import_dump(path, fmt="openai")
    trace.meta["source"] = "import:openai_log"
    return trace


def _demo() -> None:
    import json
    import os
    import tempfile

    pairs = [{"request": {"model": "gpt-x", "messages": [{"role": "user", "content": "hi"}]},
              "response": {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 2, "completion_tokens": 1}}}]
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(pairs[0]) + "\n")
    try:
        trace = import_log(path)
        assert trace.meta["source"] == "import:openai_log"
        assert trace.turns[0].text == "hello"
        print("importers/openai_log.py demo OK")
    finally:
        os.remove(path)


if __name__ == "__main__":
    _demo()
