"""The killer feature: sit between an agent and its LLM endpoint, record
every request/response as a Trace, and stream the response straight through
untouched. Point ANTHROPIC_BASE_URL or OPENAI_BASE_URL at this and every run
is recorded with zero instrumentation.

Handles both Anthropic-style (/v1/messages) and OpenAI-style
(/v1/chat/completions) traffic -- Ollama serves both, and this proxy doesn't
care which client is talking as long as it hits one of those two paths.
Anything else (e.g. /api/tags, /v1/models) is forwarded unrecorded.

Stream-safe: relays bytes to the client as they arrive from upstream while
also buffering a copy to reconstruct the turn after the stream ends.
"""
from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from formats import parse_anthropic_response, parse_anthropic_sse, parse_openai_response, parse_openai_sse
from trace import Turn, new_trace


def _fold_system(body: dict) -> list:
    """Anthropic sends `system` as a separate top-level field; fold it into
    the messages list as a synthetic system message so a Turn's `messages`
    is a single self-contained list replay.py can hand straight to Ollama."""
    messages = list(body.get("messages") or [])
    system = body.get("system")
    if system:
        text = system if isinstance(system, str) else "".join(
            b.get("text", "") for b in system if isinstance(b, dict))
        messages = [{"role": "system", "content": text}] + messages
    return messages


def _detect_format(path: str) -> str | None:
    if path.startswith("/v1/messages"):
        return "anthropic"
    if path.endswith("/chat/completions"):
        return "openai"
    return None


class RecordingState:
    def __init__(self, out_path: str, upstream: str):
        self.out_path = out_path
        self.trace = new_trace("proxy", upstream=upstream)
        self.lock = threading.Lock()

    def add_turn(self, turn: Turn) -> None:
        with self.lock:
            turn.index = len(self.trace.turns)
            self.trace.turns.append(turn)
            self.trace.save(self.out_path)  # persist after every turn: a long agent
            # session should survive a crash mid-run, not lose everything.


def make_handler(state: RecordingState, upstream: str):
    parts = urlsplit(upstream)
    up_host, up_port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quieter default logging
            print(f"[proxy] {self.address_string()} {fmt % args}")

        def do_GET(self):
            self._forward(record=False)

        def do_POST(self):
            fmt = _detect_format(self.path)
            self._forward(record=fmt is not None, fmt=fmt)

        def _forward(self, record: bool, fmt: str | None = None):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
            req_json = json.loads(body) if body else {}
            is_stream = bool(req_json.get("stream"))

            conn = http.client.HTTPConnection(up_host, up_port, timeout=600)
            fwd_headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in ("host", "content-length", "connection")}
            fwd_headers["Content-Length"] = str(len(body))
            fwd_headers["Connection"] = "close"
            t0 = time.time()  # started before the request: for non-streaming calls, getresponse()
            # below blocks until Ollama has generated the ENTIRE reply, so nearly all wall-clock
            # time happens inside that call, not in the body-read loop after it.
            try:
                conn.request(self.command, self.path, body=body, headers=fwd_headers)
                upstream_resp = conn.getresponse()
            except (ConnectionError, OSError) as e:
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"agentdiff proxy: upstream unreachable: {e}"}).encode())
                return

            self.send_response(upstream_resp.status)
            for k, v in upstream_resp.getheaders():
                if k.lower() in ("transfer-encoding", "content-length", "connection"):
                    continue
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            buf = bytearray()
            while True:
                chunk = upstream_resp.read(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break  # client hung up; keep recording what we already forwarded
            latency_ms = (time.time() - t0) * 1000

            if not record or upstream_resp.status >= 400:
                return
            try:
                self._record_turn(fmt, req_json, buf, is_stream, latency_ms)
            except Exception as e:  # recording must never take the proxy down
                print(f"[proxy] WARNING: failed to record turn: {e}")

        def _record_turn(self, fmt, req_json, buf: bytearray, is_stream: bool, latency_ms: float):
            raw_text = buf.decode("utf-8", errors="replace")
            if fmt == "anthropic":
                resp_json = parse_anthropic_sse(raw_text) if is_stream else json.loads(raw_text)
                parsed = parse_anthropic_response(resp_json)
                messages = _fold_system(req_json)
                tools = req_json.get("tools") or []
            else:
                resp_json = parse_openai_sse(raw_text) if is_stream else json.loads(raw_text)
                parsed = parse_openai_response(resp_json)
                messages = req_json.get("messages") or []
                tools = req_json.get("tools") or []

            turn = Turn(
                index=-1,  # assigned by add_turn
                messages=messages,
                tools=tools,
                model_choice=req_json.get("model", ""),
                tool_calls=parsed.tool_calls,
                text=parsed.text,
                stop_reason=parsed.stop_reason,
                usage=parsed.usage,
                latency_ms=latency_ms,
                malformed=parsed.malformed,
                malformed_reason=parsed.malformed_reason,
                raw=resp_json if parsed.malformed else None,
            )
            state.add_turn(turn)
            print(f"[proxy] recorded turn {turn.index}: model={turn.model_choice!r} "
                  f"tool_calls={[t['name'] for t in turn.tool_calls]} "
                  f"{'MALFORMED: ' + str(turn.malformed_reason) if turn.malformed else ''}")

    return ProxyHandler


def run(host: str, port: int, upstream: str, out_path: str) -> None:
    state = RecordingState(out_path, upstream)
    handler = make_handler(state, upstream)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"[proxy] listening on http://{host}:{port} -> forwarding to {upstream}")
    print(f"[proxy] recording turns to {out_path}")
    print(f"[proxy] point ANTHROPIC_BASE_URL or OPENAI_BASE_URL at http://{host}:{port} and run your agent")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.trace.save(out_path)
        print(f"\n[proxy] stopped. {len(state.trace.turns)} turn(s) recorded to {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Record an agent run by proxying its LLM traffic.")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1 -- local only)")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--upstream", default="http://127.0.0.1:11434", help="real LLM endpoint to forward to")
    ap.add_argument("--out", default="trace.json")
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("agentdiff proxy binds to localhost only; refusing --host " + args.host)
    run(args.host, args.port, args.upstream, args.out)


if __name__ == "__main__":
    main()
