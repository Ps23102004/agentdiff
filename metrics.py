"""Metrics that fall out of a diff: divergence rate, first divergence (the
single most informative number), tool-call validity per model, and measured
(not estimated) tokens/latency per turn -- including what the replay itself
cost, since a comparison tool that hides its own bill is being dishonest
about the tradeoff it's helping you make.

Lockstep measures decision agreement, not task success. These numbers say
where B diverged from A, never who was "right" -- there is deliberately no
score, no winner, no ranking here.
"""
from __future__ import annotations

import argparse
import json

DIVERGENT_VERDICTS = ("divergent", "malformed", "stopped")


def _side_stats(turns: list, side: str) -> dict:
    total_tokens_in = total_tokens_out = 0
    total_latency_ms = 0.0
    latency_n = 0
    attempted_tool_call = well_formed_tool_call = 0
    for t in turns:
        turn = t.get(side)
        if turn is None:
            continue
        usage = turn.get("usage") or {}
        total_tokens_in += usage.get("input_tokens", 0) or 0
        total_tokens_out += usage.get("output_tokens", 0) or 0
        if turn.get("latency_ms") is not None:
            total_latency_ms += turn["latency_ms"]
            latency_n += 1
        if turn.get("tool_calls"):
            attempted_tool_call += 1
            if not turn.get("malformed"):
                well_formed_tool_call += 1
    return {
        "tokens_in": total_tokens_in,
        "tokens_out": total_tokens_out,
        "tokens_total": total_tokens_in + total_tokens_out,
        "avg_latency_ms": round(total_latency_ms / latency_n, 1) if latency_n else None,
        "tool_call_validity_rate": (round(well_formed_tool_call / attempted_tool_call, 3)
                                     if attempted_tool_call else None),
        "tool_call_attempts": attempted_tool_call,
    }


def compute_metrics(diff_result: dict) -> dict:
    turns = diff_result["turns"]
    counts = {}
    for t in turns:
        counts[t["verdict"]] = counts.get(t["verdict"], 0) + 1
    comparable = len(turns)  # includes stopped turns deliberately: a trace ending early IS a divergence
    n_divergent = sum(counts.get(v, 0) for v in DIVERGENT_VERDICTS)
    divergence_rate = round(n_divergent / comparable, 3) if comparable else None

    a_stats, b_stats = _side_stats(turns, "a"), _side_stats(turns, "b")
    replay_cost = {
        "tokens_total": b_stats["tokens_total"],
        "usd": 0.0,  # local Ollama: no metered API cost. Populate when cloud replay ships.
        "note": "local Ollama replay -- $0 API cost; token counts above are what the comparison itself consumed",
    }

    return {
        "verdict_counts": counts,
        "turns_compared": comparable,
        "divergence_rate": divergence_rate,
        "first_divergence_index": diff_result.get("first_divergence_index"),
        "model_a": {"meta": diff_result.get("trace_a_meta"), **a_stats},
        "model_b": {"meta": diff_result.get("trace_b_meta"), **b_stats},
        "replay_cost": replay_cost,
        "disclaimer": ("Divergence measures decision AGREEMENT between A and B, not task success. "
                        "A diverging model may well be the correct one -- this tool surfaces "
                        "difference, it does not crown a winner."),
    }


def main():
    ap = argparse.ArgumentParser(description="Compute aggregate metrics from a diff.json.")
    ap.add_argument("--diff", required=True)
    ap.add_argument("--out", default=None, help="default: print to stdout")
    args = ap.parse_args()
    with open(args.diff) as f:
        diff_result = json.load(f)
    metrics = compute_metrics(diff_result)
    text = json.dumps(metrics, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"[metrics] wrote {args.out}")
    else:
        print(text)


def _demo() -> None:
    diff_result = {
        "trace_a_meta": {"model": "A"}, "trace_b_meta": {"model": "B"}, "first_divergence_index": 1,
        "turns": [
            {"index": 0, "verdict": "identical",
             "a": {"usage": {"input_tokens": 10, "output_tokens": 5}, "latency_ms": 100, "tool_calls": []},
             "b": {"usage": {"input_tokens": 10, "output_tokens": 4}, "latency_ms": 50, "tool_calls": []}},
            {"index": 1, "verdict": "divergent",
             "a": {"usage": {"input_tokens": 20, "output_tokens": 8}, "latency_ms": 120,
                   "tool_calls": [{"name": "Read"}], "malformed": False},
             "b": {"usage": {"input_tokens": 20, "output_tokens": 3}, "latency_ms": 40,
                   "tool_calls": [{"name": "Bash"}], "malformed": False}},
        ],
    }
    m = compute_metrics(diff_result)
    assert m["divergence_rate"] == 0.5
    assert m["first_divergence_index"] == 1
    assert m["model_b"]["tokens_total"] == 37
    assert m["model_b"]["tool_call_validity_rate"] == 1.0
    assert m["replay_cost"]["usd"] == 0.0
    print("metrics.py demo OK")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        _demo()
