# agentdiff — spec

**Would a different model have done better? Stop guessing. Replay and see.**

Record an agent run once. Replay the exact same trace against any other model.
See precisely where they diverge, and judge for yourself which was right.

Model choice today is vibes and leaderboards. `agentdiff` makes it evidence:
your task, your prompts, your tools, side by side.

## Why this doesn't exist

Searching for it returns **nothing**. LangSmith, Langfuse and Phoenix all
*record* agent traces — that space is crowded. None of them let you take a
recorded trace and **re-run it against a different model to compare decisions**.
Observability tools answer "what happened". This answers "what would have
happened instead".

## The core idea: lockstep replay

An agent run is a sequence of turns. Each turn the model sees the conversation
so far plus tool results, and decides what to do next.

**Lockstep replay** feeds model B the *exact same context* model A saw at each
turn — including A's tool results — and records what B would have decided.
Deterministic, cheap, no sandbox, no side effects.

When B chooses differently, that is the finding. Everything after that point in
B's world is counterfactual, and the tool says so plainly rather than pretending
to simulate it.

**Why not free-run?** Letting B actually execute needs a sandbox, real side
effects, and the runs stop being comparable after the first divergence. v1 is
lockstep and is honest about the limit. Free-run is a documented non-goal, not
an oversight.

## What it records

A trace is a portable JSON file — no vendor lock-in:

```
trace := { meta, turns[] }
turn  := { index, messages[], tools[], model_choice, tool_calls[],
           tool_results[], usage, latency_ms }
```

Capture paths (v1):
- **Proxy mode** — sit between an agent and its endpoint, record everything.
  Works with any OpenAI- or Anthropic-compatible client. No code changes.
- **Import** — read an existing trace: Claude Code session JSONL, an
  OpenAI-format log, or a raw request/response dump.

The proxy is the killer feature: point `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL`
at it and every run is recorded, with zero instrumentation.

## The diff

Per turn, classify B's decision against A's:

| Verdict | Meaning |
|---|---|
| `identical` | same tool, same arguments |
| `equivalent` | same tool, arguments differ but semantically the same |
| `divergent` | different tool, or a materially different argument |
| `stopped` | B ended the turn where A continued (or vice versa) |
| `malformed` | B produced output the harness could not parse |

`malformed` matters as much as the rest: a model that emits unparseable tool
calls fails in practice regardless of how well it reasons.

Divergence classification is **deterministic first** — exact match, then
normalised argument comparison. A model call is used only for the
`identical` vs `equivalent` judgement on argument text, and it is optional.

## Metrics that fall out

- **Divergence rate** — what fraction of turns B decided differently
- **First divergence** — the turn where the runs part company (usually the most
  informative single number)
- **Tool-call validity** — how often each model emitted well-formed calls
- **Cost and latency per turn**, measured not estimated
- **Efficiency** — turns A took vs where B was heading

## Local-first

Runs entirely against local Ollama by default. Cloud endpoints are opt-in and
require an explicit flag plus a key — never implicit, never a silent egress.

Replay is embarrassingly parallel across turns, but on a 36 GiB machine models
must be loaded **one at a time**. Serialize model loads; parallelise only within
one loaded model.

## Frontend — Apple Glass

Local web UI, single page, offline, no build step.

Two-column turn-by-turn diff over layered glass. The divergence point is the
hero moment: everything above is agreement, everything below is counterfactual,
and the boundary should be visually unmistakable without being loud.

Dark-first. Continuous rounded corners, backdrop blur, depth through z-stacking.
Honour `prefers-reduced-motion` and `prefers-reduced-transparency`; glass must
degrade to solid surfaces, never to unreadable.

## Honesty requirements

- After the first divergence, B's trace is **counterfactual**. Label it. Never
  render it as though B "completed" the task.
- Lockstep measures decision agreement, not task success. A model that diverges
  may well be right. Say so — the tool surfaces difference, it does not
  crown a winner.
- Report the tokens and cost the replay itself consumed. A comparison tool that
  hides its own bill is being dishonest about the tradeoff it is helping you make.
