"""Classify each turn of trace B against trace A: identical / equivalent /
divergent / stopped / malformed / unknown.

Deterministic first, always: exact match after normalization decides
identical vs not; different tool name or one side acting where the other
didn't is divergent, no model needed. A model is used ONLY to break the tie
between "identical" and "equivalent" when the SAME tool was called with
DIFFERENT argument text, and only when explicitly enabled -- `--no-llm`
(or simply not passing --llm-model) skips it and reports those turns as
`unknown` rather than guessing.
"""
from __future__ import annotations

import argparse
import json

from formats import loads_defensive, strip_json_fences
from replay import DEFAULT_HOST, _call_ollama_chat
from trace import Trace

VERDICTS = ("identical", "equivalent", "divergent", "stopped", "malformed", "unknown")


def _normalize(v):
    """Fold away cosmetic differences before comparing tool-call arguments:
    whitespace, JSON-encoded-as-string args, int-vs-float. Dict key order is
    already irrelevant to Python's == , so it's not handled specially here."""
    if isinstance(v, dict):
        return {k: _normalize(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_normalize(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in "{[":
            parsed = loads_defensive(s)
            if parsed is not None:
                return _normalize(parsed)
        return s
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return v


def _judge_equivalent(host: str, llm_model: str, tool_name: str, args_a, args_b, timeout: float = 120.0):
    """Returns True/False, or None if the judge call itself failed/was ambiguous
    (caller falls back to 'unknown', never guesses)."""
    prompt = (
        f"Two model runs both called the tool `{tool_name}`, with different arguments.\n"
        f"Run A arguments: {json.dumps(args_a)}\n"
        f"Run B arguments: {json.dumps(args_b)}\n"
        "Ignoring purely cosmetic differences (whitespace, key order, trivially "
        "equivalent phrasing), would these two calls have the same effect when "
        "executed? Reply with EXACTLY one word: EQUIVALENT or DIVERGENT."
    )
    try:
        resp = _call_ollama_chat(host, llm_model, [{"role": "user", "content": prompt}], [], timeout)
    except Exception:
        return None
    text = strip_json_fences((resp.get("message") or {}).get("content", "")).strip().upper()
    if "EQUIVALENT" in text and "DIVERGENT" not in text:
        return True
    if "DIVERGENT" in text:
        return False
    return None


def _tool_call_seq(turn: dict) -> list:
    return [(tc.get("name"), _normalize(tc.get("input", {}))) for tc in (turn.get("tool_calls") or [])]


def _classify_pair(a: dict, b: dict, llm_model: str | None, host: str) -> tuple:
    """Returns (verdict, reason)."""
    if a.get("malformed") or b.get("malformed"):
        reasons = [x for x in (a.get("malformed_reason") if a.get("malformed") else None,
                                b.get("malformed_reason") if b.get("malformed") else None) if x]
        return "malformed", "; ".join(reasons) or "malformed output"

    a_calls, b_calls = _tool_call_seq(a), _tool_call_seq(b)

    if not a_calls and not b_calls:
        a_text, b_text = (a.get("text") or "").strip(), (b.get("text") or "").strip()
        if a_text == b_text:
            return "identical", "same text response"
        return "divergent", "both responded with text, but the text differs"

    if bool(a_calls) != bool(b_calls):
        who_acted = "A" if a_calls else "B"
        return "divergent", f"only {who_acted} chose to call a tool; the other returned text/stopped"

    if len(a_calls) != len(b_calls) or [n for n, _ in a_calls] != [n for n, _ in b_calls]:
        return "divergent", (f"different tool(s): A called {[n for n, _ in a_calls]}, "
                              f"B called {[n for n, _ in b_calls]}")

    diffs = [(name, a_args, b_args) for (name, a_args), (_, b_args) in zip(a_calls, b_calls) if a_args != b_args]
    if not diffs:
        return "identical", "same tool(s), same arguments"

    if not llm_model:
        names = ", ".join(d[0] for d in diffs)
        return "unknown", f"same tool ({names}) but different arguments -- LLM judge disabled, cannot classify identical vs equivalent"

    verdicts = []
    for name, a_args, b_args in diffs:
        v = _judge_equivalent(host, llm_model, name, a_args, b_args)
        verdicts.append(v)
    if any(v is False for v in verdicts):
        return "divergent", "same tool, but the LLM judge found the differing arguments materially different"
    if all(v is True for v in verdicts):
        return "equivalent", "same tool, arguments differ but the LLM judge found them functionally equivalent"
    return "unknown", "LLM judge call failed or gave an ambiguous answer"


def compute_diff(trace_a: Trace, trace_b: Trace, llm_model: str | None = None, host: str = DEFAULT_HOST) -> dict:
    a_by_idx = {t.index: t.to_dict() for t in trace_a.turns}
    b_by_idx = {t.index: t.to_dict() for t in trace_b.turns}
    all_idx = sorted(set(a_by_idx) | set(b_by_idx))

    turns_out, first_divergence = [], None
    for i in all_idx:
        a, b = a_by_idx.get(i), b_by_idx.get(i)
        if a is None or b is None:
            side = "B" if a is not None else "A"
            verdict, reason = "stopped", f"{side} has no turn at index {i}: the other trace ended first"
        else:
            verdict, reason = _classify_pair(a, b, llm_model, host)
        if verdict in ("divergent", "malformed", "stopped") and first_divergence is None:
            first_divergence = i
        turns_out.append({"index": i, "verdict": verdict, "reason": reason, "a": a, "b": b})

    return {
        "trace_a_meta": trace_a.meta, "trace_b_meta": trace_b.meta,
        "llm_judge_model": llm_model,
        "first_divergence_index": first_divergence,
        "turns": turns_out,
    }


def main():
    ap = argparse.ArgumentParser(description="Diff two traces turn by turn.")
    ap.add_argument("--a", required=True, help="trace A (baseline)")
    ap.add_argument("--b", required=True, help="trace B (replayed/compared)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm-model", default=None, help="Ollama model to use for identical-vs-equivalent argument judging")
    ap.add_argument("--no-llm", action="store_true", help="deterministic only; ambiguous turns report as 'unknown'")
    ap.add_argument("--host", default=DEFAULT_HOST)
    args = ap.parse_args()

    llm_model = None if args.no_llm else args.llm_model
    if not args.no_llm and not args.llm_model:
        print("[diff] no --llm-model given: identical-vs-equivalent judging disabled, same as --no-llm", flush=True)

    trace_a, trace_b = Trace.load(args.a), Trace.load(args.b)
    result = compute_diff(trace_a, trace_b, llm_model=llm_model, host=args.host)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    counts = {}
    for t in result["turns"]:
        counts[t["verdict"]] = counts.get(t["verdict"], 0) + 1
    fd = result["first_divergence_index"]
    print(f"[diff] {len(result['turns'])} turn(s) -> {counts}")
    print(f"[diff] first divergence: turn {fd}" if fd is not None else "[diff] no divergence found")
    print(f"[diff] wrote {args.out}")


def _demo() -> None:
    from trace import Turn, new_trace

    a = new_trace("x")
    a.turns = [
        Turn(index=0, tool_calls=[{"id": "1", "name": "Read", "input": {"file_path": "/a"}}], stop_reason="tool_use"),
        Turn(index=1, tool_calls=[{"id": "2", "name": "Write", "input": {"path": "/b", "content": "x  "}}], stop_reason="tool_use"),
        Turn(index=2, text="done", stop_reason="end_turn"),
    ]
    b = new_trace("y")
    b.turns = [
        Turn(index=0, tool_calls=[{"id": "1", "name": "Read", "input": {"file_path": "/a"}}], stop_reason="tool_use"),
        Turn(index=1, tool_calls=[{"id": "2", "name": "Bash", "input": {"command": "rm -rf /b"}}], stop_reason="tool_use"),
    ]
    result = compute_diff(a, b, llm_model=None)
    verdicts = [t["verdict"] for t in result["turns"]]
    assert verdicts == ["identical", "divergent", "stopped"], verdicts
    assert result["first_divergence_index"] == 1

    # identical after normalization (trailing whitespace) despite no LLM
    a2 = new_trace("x")
    a2.turns = [Turn(index=0, tool_calls=[{"id": "1", "name": "Write", "input": {"content": "x  "}}])]
    b2 = new_trace("y")
    b2.turns = [Turn(index=0, tool_calls=[{"id": "1", "name": "Write", "input": {"content": "x"}}])]
    r2 = compute_diff(a2, b2, llm_model=None)
    assert r2["turns"][0]["verdict"] == "identical", r2["turns"][0]

    # same tool, materially different args, no LLM -> unknown (never guesses)
    a3 = new_trace("x")
    a3.turns = [Turn(index=0, tool_calls=[{"id": "1", "name": "Write", "input": {"content": "hello"}}])]
    b3 = new_trace("y")
    b3.turns = [Turn(index=0, tool_calls=[{"id": "1", "name": "Write", "input": {"content": "goodbye"}}])]
    r3 = compute_diff(a3, b3, llm_model=None)
    assert r3["turns"][0]["verdict"] == "unknown", r3["turns"][0]

    # malformed takes priority even if a tool call superficially matches
    a4 = new_trace("x")
    a4.turns = [Turn(index=0, text="ok", stop_reason="end_turn")]
    b4 = new_trace("y")
    b4.turns = [Turn(index=0, malformed=True, malformed_reason="empty response")]
    r4 = compute_diff(a4, b4, llm_model=None)
    assert r4["turns"][0]["verdict"] == "malformed"

    print("diff.py demo OK")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        _demo()
