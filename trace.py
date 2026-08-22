"""Portable trace format for agentdiff.

trace := { schema_version, meta, turns[] }
turn  := { index, messages[], tools[], model_choice, tool_calls[],
           tool_results[], text, stop_reason, usage, latency_ms, raw }

`messages` on turn i is the FULL context (Anthropic-style role/content list,
system folded in as a {"role":"system",...} entry) the model saw BEFORE
making the decision recorded on that turn -- i.e. everything turn i's tool
calls and tool results are a response to. This is what lockstep replay
re-sends to model B unmodified.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

SCHEMA_VERSION = 1


@dataclass
class Turn:
    index: int
    messages: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    model_choice: str = ""
    tool_calls: list = field(default_factory=list)     # [{id, name, input}]
    tool_results: list = field(default_factory=list)   # [{tool_use_id, content, is_error}]
    text: str = ""
    stop_reason: Optional[str] = None
    usage: dict = field(default_factory=dict)           # {input_tokens, output_tokens}
    latency_ms: Optional[float] = None
    malformed: bool = False
    malformed_reason: Optional[str] = None
    raw: Optional[dict] = None                          # forensics: original response payload

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Turn":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Trace:
    meta: dict = field(default_factory=dict)
    turns: list = field(default_factory=list)  # list[Turn]

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "meta": self.meta,
            "turns": [t.to_dict() if isinstance(t, Turn) else t for t in self.turns],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trace":
        turns = [Turn.from_dict(t) for t in d.get("turns", [])]
        return cls(meta=d.get("meta", {}), turns=turns)

    def save(self, path: str) -> None:
        tmp = f"{path}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, path)  # atomic on same filesystem

    @classmethod
    def load(cls, path: str) -> "Trace":
        with open(path) as f:
            d = json.load(f)
        if d.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"{path}: unsupported trace schema_version "
                f"{d.get('schema_version')!r} (expected {SCHEMA_VERSION})"
            )
        return cls.from_dict(d)


def new_trace(source: str, **meta: Any) -> Trace:
    """meta.source identifies provenance: proxy | import:claude_code |
    import:openai_log | import:raw_dump | replay."""
    import datetime

    m = {"source": source, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    m.update(meta)
    return Trace(meta=m)


def _demo() -> None:
    t = new_trace("import:claude_code", session="abc.jsonl")
    t.turns.append(Turn(index=0, messages=[{"role": "user", "content": "hi"}],
                         model_choice="claude-3-x", text="hello", stop_reason="end_turn",
                         usage={"input_tokens": 3, "output_tokens": 1}))
    t.turns.append(Turn(index=1, tool_calls=[{"id": "t1", "name": "Read", "input": {"file_path": "/x"}}],
                         model_choice="claude-3-x", stop_reason="tool_use"))
    path = "/tmp/agentdiff_trace_demo.json"
    t.save(path)
    loaded = Trace.load(path)
    assert loaded.meta["source"] == "import:claude_code"
    assert len(loaded.turns) == 2
    assert loaded.turns[1].tool_calls[0]["name"] == "Read"
    assert isinstance(loaded.turns[0], Turn)
    os.remove(path)
    print("trace.py demo OK")


if __name__ == "__main__":
    _demo()
