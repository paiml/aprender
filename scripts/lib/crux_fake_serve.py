#!/usr/bin/env python3
"""crux_fake_serve.py: a FIXTURE server for scripts/check_crux_serve_code.sh (#3962). Never a comparator.

It speaks the wire of each apr serve generation route and can break any of them
on demand, so every protocol fault crux_serve_routes.py claims to catch can be
planted and seen to go RED. The answer it gives is always `<answer>4</answer>`.

  --index normal   GET / lists the routes below
  --index extra    ... plus `POST /v1/brand-new`, a route no CRUX table knows
  --index none     GET / is plain text (the APR-CPU fallback router's shape)
  --fault NAME     break every stream/body the named way:
                   ok | no_done | zero_deltas | no_finish | empty_text | http_500 | bad_json
                   | slow (answers right, 1 s late: a sweep outlived by its timeout, #4341)
Also serves POST /apply-template (the reference renderer), echoing a rendered prompt.
Usage: crux_fake_serve.py --port P [--index normal] [--fault ok]
"""
import argparse
import json
import time
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROUTES = ["GET /", "GET /health", "POST /v1/chat/completions", "POST /v1/chat/completions/stream",
          "POST /v1/completions", "POST /generate", "POST /stream/generate", "POST /api/chat",
          "POST /api/generate", "POST /v1/responses", "POST /v1/messages", "POST /tokenize"]
ANSWER = "<answer>4</answer>"


def _check_sampling_rejection(p, body):
    if A.reject_completions_seed and p == "/v1/completions" and "seed" in body:
        return json.dumps({"error": 'unknown or unsupported field "seed" is not supported'})
    if not (A.require_sampling and p in ("/v1/completions", "/v1/responses", "/v1/messages")):
        return None
    missing = next((k for k in ("temperature", "seed") if body.get(k) is None), None)
    return json.dumps({"error": f"missing required sampling field `{missing}`"}) if missing else None


def _check_post_rejections(p, body):
    err = _check_sampling_rejection(p, body)
    if err is not None or p != "/v1/messages":
        return err
    if any(m.get("role") == "system" for m in (body.get("messages") or [])):
        return json.dumps({"error": {"type": "invalid_request_error", "message": "system role belongs in top-level `system`"}})
    return None


def _nonstream_payload(p, text):
    return {
        "/v1/chat/completions": {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]},
        "/v1/completions": {"choices": [{"text": text, "finish_reason": "stop"}]},
        "/generate": {"text": text},
        "/api/chat": {"message": {"content": text}, "done": True},
        "/api/generate": {"response": text, "done": True},
        "/v1/responses": {"object": "response", "status": "completed",
                          "output": [{"type": "message", "role": "assistant", "status": "completed",
                                      "content": [{"type": "output_text", "text": text, "annotations": []}]}]},
        "/v1/messages": {"type": "message", "role": "assistant",
                         "content": [{"type": "text", "text": text}], "stop_reason": "end_turn"},
    }.get(p)


def _stream_openai(p, pieces):
    key = (lambda t: {"delta": {"content": t}}) if "chat" in p else (lambda t: {"text": t})
    out = ["data: " + json.dumps({"choices": [{**key(t), "finish_reason": None}]}) for t in pieces]
    if A.fault != "no_finish":
        out.append("data: " + json.dumps({"choices": [{**key(""), "finish_reason": "stop"}]}))
    if A.fault == "bad_json":
        out.append("data: {truncated")
    if A.fault != "no_done":
        out.append("data: [DONE]")
    return "\n\n".join(out) + "\n\n", "text/event-stream"


def _stream_realizar(pieces):
    out = ["event: token\ndata: " + json.dumps({"token_id": 1, "text": t}) for t in pieces]
    if A.fault != "no_done":
        out.append("event: done\ndata: " + json.dumps({"num_generated": 2}))
    return "\n\n".join(out) + "\n\n", "text/event-stream"


def _stream_responses(pieces):
    out = ["event: response.output_text.delta\ndata: " + json.dumps({"type": "response.output_text.delta", "delta": t}) for t in pieces]
    if A.fault != "no_done":
        out.append("event: response.completed\ndata: " + json.dumps({"type": "response.completed", "response": {"status": "completed"}}))
    return "\n\n".join(out) + "\n\n", "text/event-stream"


def _stream_anthropic(pieces):
    out = ["event: content_block_delta\ndata: " + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": t}}) for t in pieces]
    out.append("event: message_delta\ndata: " + json.dumps({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}))
    if A.fault != "no_done":
        out.append("event: message_stop\ndata: " + json.dumps({"type": "message_stop"}))
    return "\n\n".join(out) + "\n\n", "text/event-stream"


def _stream_named(p, pieces):
    if p == "/stream/generate":
        return _stream_realizar(pieces)
    if p == "/v1/responses":
        return _stream_responses(pieces)
    return _stream_anthropic(pieces)


def _stream_ndjson(p, pieces):
    f = (lambda t: {"message": {"content": t}}) if p == "/api/chat" else (lambda t: {"response": t})
    out = [json.dumps({**f(t), "done": False}) for t in pieces]
    if A.fault != "no_done":
        out.append(json.dumps({**f(""), "done": True, "done_reason": "stop"}))
    return "\n".join(out) + "\n", "application/x-ndjson"


def _stream_payload(p, pieces):
    if p in ("/v1/chat/completions", "/v1/chat/completions/stream", "/v1/completions"):
        return _stream_openai(p, pieces)
    if p in ("/stream/generate", "/v1/responses", "/v1/messages"):
        return _stream_named(p, pieces)
    if p in ("/api/chat", "/api/generate"):
        return _stream_ndjson(p, pieces)
    return None, None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        raw = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            return self.send(200, "{}")
        if self.path == "/":
            if A.index == "none":
                return self.send(200, "APR v2 Inference Server - POST /v1/completions", "text/plain")
            routes = ROUTES + (["POST /v1/brand-new"] if A.index == "extra" else [])
            return self.send(200, json.dumps({"service": "apr serve", "routes": routes}))
        self.send(404, "{}")

    def _send_nonstream(self, text):
        if A.fault == "bad_json":
            return self.send(200, "not json at all")
        doc = _nonstream_payload(self.path, text)
        return self.send(200, json.dumps(doc)) if doc is not None else self.send(404, "{}")

    def _send_stream(self, text):
        pieces = [text[:8], text[8:]] if text else ["", ""]
        payload, ctype = _stream_payload(self.path, pieces)
        return self.send(200, payload, ctype) if payload is not None else self.send(404, "{}")

    def _handle_post_faults(self):
        if A.fault == "slow":
            time.sleep(1)
        if A.fault == "http_500":
            self.send(500, '{"error":"planted"}')
            return True
        return False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/apply-template":
            return self.send(200, json.dumps({"prompt": "<|user|>" + body["messages"][-1]["content"] + "<|assistant|>"}))
        if self._handle_post_faults():
            return None
        err = _check_post_rejections(self.path, body)
        if err is not None:
            return self.send(400, err)
        text = "" if A.fault in ("empty_text", "zero_deltas") else ANSWER
        stream = bool(body.get("stream")) or self.path in ("/v1/chat/completions/stream", "/stream/generate")
        return self._send_stream(text) if stream else self._send_nonstream(text)


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--index", default="normal", choices=["normal", "extra", "none"])
ap.add_argument("--fault", default="ok")
ap.add_argument("--reject-completions-seed", action="store_true")
ap.add_argument("--require-sampling", action="store_true")
A = ap.parse_args(sys.argv[1:])
ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()
