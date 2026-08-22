# agentdiff

**Would a different model have done better? Stop guessing. Replay and see.**

Record an agent run once. Replay the exact same trace against a different model.
See precisely where the two diverge, and judge for yourself which decision was
right. Model choice today is mostly vibes and leaderboards — `agentdiff` makes it
evidence, using your own task, your own prompts, your own tools.

## The problem

Swapping the model behind an agent is a leap of faith. You change one line of
config, run the agent again, and compare two runs that also differ in every tool
result, every timing detail, every random seed downstream of turn one. There's no
way to isolate "did the *model* decide differently" from "did the world just play
out differently this time."

## Why this doesn't already exist

Searching turns up nothing that does this. LangSmith, Langfuse, and Phoenix all
**record** agent traces — that space is crowded and mature. None of them let you
take a recorded trace and **replay it against a different model to compare
decisions turn-by-turn**. Observability tools answer "what happened." `agentdiff`
answers "what would this other model have done, at the exact same decision point."

## How it works

A trace is a portable JSON file: `{ meta, turns[] }`, where each turn holds the
messages, tools, model's choice, tool calls/results, usage, and latency.

**Lockstep replay** is the core idea: feed model B the *exact same context* model A
saw at each turn — including A's tool results — and record what B would have
decided. Deterministic, cheap, no sandbox, no side effects. The moment B chooses
differently, that's the finding — and everything in B's trace after that point is
counterfactual, labeled as such rather than presented as if B "completed" anything.

```
record (proxy) or import  ->  trace.json  ->  replay against model B (lockstep)
                                                       |
                                     diff each turn: identical / equivalent /
                                     divergent / stopped / malformed
```

- **Proxy mode** sits between an agent and its LLM endpoint and records every turn
  with zero code changes — point `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL` at it.
- **Import** reads an existing trace from a Claude Code session JSONL, an
  OpenAI-format log, or a raw request/response dump.
- **Diff classification is deterministic first** (exact match, then normalized
  argument comparison); a model call is used only, and optionally, for judging
  whether differing arguments are semantically equivalent.
- Free-running B (letting it actually execute divergent tool calls) is a
  documented non-goal for v1, not an oversight — it needs a sandbox and real side
  effects, and the runs stop being comparable after the first divergence anyway.

## Install

No dependencies to install — pure Python standard library. You need:

- Python 3.10+
- A local [Ollama](https://ollama.com) server for replay/record against local
  models (cloud endpoints are opt-in via explicit flag + key, never implicit)

```bash
git clone <this-repo>
cd agentdiff
python3 cli.py serve   # opens the shipped sample diff in the viewer
```

## Usage

```bash
# record: proxy an agent's traffic and capture every turn
python3 cli.py record --upstream http://127.0.0.1:11434 --out trace.json

# import: pull in an existing trace instead of recording live
python3 cli.py import claude_code --input ~/.claude/projects/.../some-session.jsonl --out trace.json

# replay: lockstep-replay a recorded trace against a different model
python3 cli.py replay --trace trace.json --model llama3.1:8b --out trace_b.json

# diff: classify every turn of B against A
python3 cli.py diff --a trace.json --b trace_b.json --out diff.json --metrics-out metrics.json

# serve: open the local diff viewer
python3 cli.py serve --diff diff.json
```

## Metrics that fall out of a diff

Divergence rate, first-divergence turn (usually the single most informative
number), tool-call validity per model, cost and latency per turn (measured, not
estimated), and how many turns A took vs. where B was heading.

## Measured results

- **Proxy verified relaying 173 SSE events with streaming intact** — confirmed the
  proxy passes a real streamed response through untouched.
- **Claude Code JSONL importer verified against 6 real sessions**, up to 362 turns,
  imported in 0.14s.
- **Two-model replay is not yet verified live.** The lockstep replay path (actually
  running turn-by-turn against a second model and diffing the result) has been
  built and exercised against synthetic fixtures, but has not yet been run
  end-to-end against two real local models on a real session. Treat it as
  implemented-but-unverified until that run happens — this README will not claim
  otherwise before it does.

## Limitations

- Lockstep measures **decision agreement, not task success**. A model that diverges
  from A may well be making the better call — the tool surfaces where two models
  disagree, it does not crown a winner.
- After the first divergence, B's trace is counterfactual: B never actually saw the
  real world react to its different choice, only a continuation seeded from A's
  world. The tool labels this; it is on you to read the label.
- No free-run mode in v1 — replay only reproduces decisions, it doesn't execute
  B's divergent tool calls for real.
- Replay reports the tokens and cost the comparison itself consumed, so you can see
  the price of running the comparison, not just its result.

## License

MIT — see [LICENSE](LICENSE).
