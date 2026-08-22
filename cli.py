"""agentdiff CLI: record, import, replay, diff, serve."""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import webbrowser
from pathlib import Path

import diff as diff_mod
import metrics as metrics_mod
import proxy as proxy_mod
import replay as replay_mod
from importers import claude_code, openai_log, raw_dump
from trace import Trace

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLE_DIFF = REPO_ROOT / "samples" / "sample_diff.json"


def cmd_record(args):
    proxy_mod.run(args.host, args.port, args.upstream, args.out)


def cmd_import(args):
    if args.importer == "claude_code":
        trace = claude_code.import_session(args.input)
    elif args.importer == "openai_log":
        trace = openai_log.import_log(args.input)
    elif args.importer == "raw_dump":
        trace = raw_dump.import_dump(args.input)
    else:
        raise SystemExit(f"unknown importer {args.importer!r}")
    trace.save(args.out)
    print(f"[import] {len(trace.turns)} turn(s) -> {args.out}")


def cmd_replay(args):
    trace_a = Trace.load(args.trace)
    if not trace_a.turns:
        raise SystemExit(f"{args.trace}: no turns to replay")
    trace_b = replay_mod.replay(trace_a, args.model, host=args.host, timeout=args.timeout, max_turns=args.max_turns)
    trace_b.meta["source_trace_path"] = args.trace
    trace_b.save(args.out)
    n_malformed = sum(1 for t in trace_b.turns if t.malformed)
    print(f"\n[replay] {len(trace_b.turns)} turn(s) replayed as {args.model!r} -> {args.out} ({n_malformed} malformed)")


def cmd_diff(args):
    llm_model = None if args.no_llm else args.llm_model
    if not args.no_llm and not args.llm_model:
        print("[diff] no --llm-model given: identical-vs-equivalent judging disabled, same as --no-llm")
    trace_a, trace_b = Trace.load(args.a), Trace.load(args.b)
    result = diff_mod.compute_diff(trace_a, trace_b, llm_model=llm_model, host=args.host)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    counts = {}
    for t in result["turns"]:
        counts[t["verdict"]] = counts.get(t["verdict"], 0) + 1
    print(f"[diff] {len(result['turns'])} turn(s) -> {counts}")
    fd = result["first_divergence_index"]
    print(f"[diff] first divergence: turn {fd}" if fd is not None else "[diff] no divergence found")
    print(f"[diff] wrote {args.out}")
    if args.metrics_out:
        m = metrics_mod.compute_metrics(result)
        with open(args.metrics_out, "w") as f:
            json.dump(m, f, indent=2)
        print(f"[diff] wrote {args.metrics_out}")


def cmd_serve(args):
    diff_path = Path(args.diff) if args.diff else DEFAULT_SAMPLE_DIFF
    if not diff_path.exists():
        raise SystemExit(f"{diff_path}: not found. Run `diff` first, or omit --diff to use the shipped sample.")
    with open(diff_path) as f:
        diff_result = json.load(f)
    payload = {"diff": diff_result, "metrics": metrics_mod.compute_metrics(diff_result)}
    payload_bytes = json.dumps(payload).encode()
    frontend_dir = REPO_ROOT / "frontend"

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            if self.path in ("/api/data", "/api/data/"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
                return
            rel = "index.html" if self.path in ("/", "") else self.path.lstrip("/")
            fpath = (frontend_dir / rel).resolve()
            if frontend_dir not in fpath.parents and fpath != frontend_dir:
                self.send_response(403)
                self.end_headers()
                return
            if not fpath.is_file():
                self.send_response(404)
                self.end_headers()
                return
            ctype = "text/html" if fpath.suffix == ".html" else (
                "text/css" if fpath.suffix == ".css" else (
                "application/javascript" if fpath.suffix == ".js" else "application/octet-stream"))
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("agentdiff serve binds to localhost only; refusing --host " + args.host)
    server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[serve] {url} (diff: {diff_path})")
    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] stopped")


def main():
    ap = argparse.ArgumentParser(prog="agentdiff", description=
                                  "Record an agent run, replay it against a different model, see where they diverge.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("record", help="proxy an agent's LLM traffic and record every turn")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--upstream", default="http://127.0.0.1:11434")
    p.add_argument("--out", default="trace.json")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("import", help="import an existing trace from another format")
    p.add_argument("importer", choices=["claude_code", "openai_log", "raw_dump"])
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="trace.json")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("replay", help="lockstep-replay a trace against a different model")
    p.add_argument("--trace", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--host", default=replay_mod.DEFAULT_HOST)
    p.add_argument("--out", required=True)
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--timeout", type=float, default=300.0)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("diff", help="classify each turn of B against A")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--metrics-out", default=None)
    p.add_argument("--llm-model", default=None)
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--host", default=replay_mod.DEFAULT_HOST)
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("serve", help="open the Apple-Glass diff viewer")
    p.add_argument("--diff", default=None, help="default: shipped synthetic sample")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8420)
    p.add_argument("--no-open", action="store_true")
    p.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
