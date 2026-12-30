#!/usr/bin/env python3
"""crux_serve_routes.py: the CRUX serve verb over EVERY route `apr serve` mounts (#3962).

WHERE THE ROUTES COME FROM. The running server's own `GET /`. The realizar router
builds that index from the same table it mounts (router.rs `route_table` ->
`advertised_routes`), so what is listed is what is served, for this file format,
on this build. Nothing here restates the route list. model_ladder.sh used to grep
router.rs and then filter it through a hand-written regex of four paths, so a
fifth generation route was never probed. Here the universe is the index, and
every entry in it must be CLASSIFIED below:
  GENERATION      a route that turns a prompt into text. It is driven with every
                  CRUX prompt of the verb, in each mode its wire supports.
  NOT_GENERATION  a route that returns no model text (health, tokenize, embeddings,
                  metrics...). It is listed in the receipt with its reason and is
                  never counted as a green serve cell.
An indexed route that is in NEITHER table is RED `unclassified_route`, so a new
endpoint cannot ship unprobed just because nobody added it to a list. This is the
must-RED case scripts/check_crux_serve_code.sh plants. A server whose `GET /`
returns no route index is RED `no_route_index`: its surface cannot be derived, so
it cannot be covered. Measured at fc942f6be, that is apr's APR-CPU fallback
router and its safetensors-inspection router.

WHAT A SERVE CELL IS. One (route, mode, prompt). The mode is `nonstream` (verb key
`serve run`) or `stream` (verb key `serve stream`). The reply is written as the
row contract v1 JSON the judge reads with parse_engine_json:
  {"text": <final turn, raw>, "turns": [...]?, "protocol_fault": str|null,
   "refused": str|null,
   "reported": {"route", "mode", "http", "chunks", "terminal", "finish_reason",
                "rendered_prompts", "thinking_requested", "thinking_control"}}
`text` is RAW, think blocks included. The oracle (scripts/lib/crux_oracles.py)
strips those itself, so an unclosed one comes out as `think_unclosed`, never as
an empty answer.

`protocol_fault` is non-null when the wire itself broke, and the cell is then RED
whatever the text says (#3957 F4c, quorum Q6):
  http_<code>          not 200
  empty_text           200 with no text in the route's reply field
  stream_zero_deltas   a stream that delivered no content chunk
  stream_truncated     a stream that ended without its terminal event: OpenAI SSE
                       `data: [DONE]`, realizar SSE `event: done`, or an NDJSON
                       object with `"done": true`
  stream_no_finish     an OpenAI SSE stream where no chunk carried finish_reason
  unparseable          a body or chunk that is not the route's JSON
  unreachable          the connection failed or timed out
A protocol fault is a MEASUREMENT, not a refusal: the cell ran and the route broke.

MULTI-TURN. A prompt with N user turns is answered one turn at a time. Each
request carries the history so far, including the server's own earlier replies,
exactly as the vLLM driver's conversation_turns does. Every reply goes in `turns`.

RAW-PROMPT ROUTES (/generate, /v1/completions, /stream/generate, ...) apply no
chat template, so sending them the bare user text would ask a different question
from the one the chat routes get. The conversation is therefore RENDERED by the
reference renderer, llama.cpp's `/apply-template` on the same GGUF, with
enable_thinking set explicitly. Each rendered string's sha256 goes into the row
(quorum Q5: the rendered prompt string is recorded per engine). With no renderer,
those routes are REFUSED with the reason; they are never sent unrendered text.

THINKING. apr serve reads no per-request thinking toggle on any of its routers
(measured: none reads enable_thinking, chat_template_kwargs or think). So
`thinking_control` records what was requested and that apr cannot be told it.
The Qwen3 template pre-fills an empty think block, which makes apr serve
thinking-OFF by construction.

NO CLOCK IS READ for a rate. TTFT and decode rate belong to
`apr test llm bench` (PERF-009).

CLI
  crux_serve_routes.py plan  (--url U | --index-file F)   prints the classified universe as one JSON
  crux_serve_routes.py oracle-routes                      prints the comparator routes (comma list, #3962 B4)
  crux_serve_routes.py drive --url U --route 'POST /x' --mode nonstream|stream
                             --prompt-file P.json --max-tokens N [--temperature 0] [--seed 0]
                             [--render-url R] [--thinking off|on] [--device D] --out O.json
Exit codes:
  drive  0  an answer was read with no protocol fault
         3  protocol fault (the JSON names it)
         4  refused, not measured (no renderer; route not a generation route;
            mode the wire lacks)
         2  usage
  plan   0  every indexed route classified
         1  unclassified route(s), or no index
         2  usage
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

# kind -> how the request is built and where the reply's text is read from.
#   chat_messages   OpenAI chat: messages in; choices[].message.content, or delta.content when streaming
#   text_prompt     OpenAI completions: rendered prompt in; choices[].text
#   raw_generate    realizar GenerateRequest: rendered prompt in; `text`
#   raw_sse         realizar /stream/generate: always SSE, `event: token` then `event: done`
#   raw_batch       prompts: [rendered] in; results[0].text
#   ollama_chat     messages in; message.content, NDJSON when streaming
#   ollama_generate prompt in (the server applies the template); `response`, NDJSON when streaming
# `modes` are the modes the WIRE supports: a route that cannot stream is never asked to.
GENERATION = {
    "POST /v1/chat/completions":        {"kind": "chat_messages", "modes": ("nonstream", "stream")},
    "POST /v1/chat/completions/stream": {"kind": "chat_messages", "modes": ("stream",)},
    "POST /v1/completions":             {"kind": "text_prompt", "modes": ("nonstream", "stream")},
    "POST /generate":                   {"kind": "raw_generate", "modes": ("nonstream",)},
    "POST /stream/generate":            {"kind": "raw_sse", "modes": ("stream",)},
    "POST /realize/generate":           {"kind": "raw_sse", "modes": ("stream",)},
    "POST /batch/generate":             {"kind": "raw_batch", "modes": ("nonstream",)},
    "POST /realize/batch":              {"kind": "raw_batch", "modes": ("nonstream",)},
    "POST /v1/batch/completions":       {"kind": "raw_batch", "modes": ("nonstream",)},
    "POST /api/chat":                   {"kind": "ollama_chat", "modes": ("nonstream", "stream")},
    "POST /api/generate":               {"kind": "ollama_generate", "modes": ("nonstream", "stream")},
    "POST /v1/responses":               {"kind": "openai_responses", "modes": ("nonstream", "stream")},
    "POST /v1/messages":                {"kind": "anthropic_messages", "modes": ("nonstream", "stream")},
}
NOT_GENERATION = {
    "GET /": "the route index itself",
    "GET /health": "liveness", "GET /health/live": "liveness", "GET /health/ready": "readiness",
    "GET /ready": "readiness", "GET /models": "model listing", "GET /v1/models": "model listing",
    "POST /tokenize": "token ids, no generation", "POST /batch/tokenize": "token ids, no generation",
    "POST /realize/embed": "embedding vector", "POST /v1/embeddings": "embedding vector",
    "POST /api/embeddings": "embedding vector",
    "GET /realize/model": "model metadata", "POST /realize/reload": "model reload",
    "GET /metrics": "telemetry", "GET /metrics/dispatch": "telemetry",
    "POST /metrics/dispatch/reset": "telemetry reset", "GET /v1/metrics": "telemetry",
    "GET /v1/effective-config": "server configuration",
    "POST /v1/predict": "classical-model prediction (503 for an LLM)",
    "POST /v1/explain": "classical-model explanation (503 for an LLM)",
    "GET /v1/audit/:request_id": "audit record lookup",
    "POST /v1/gpu/warmup": "GPU warmup", "GET /v1/gpu/status": "GPU status",
    "GET /api/tags": "ollama model listing", "POST /api/show": "ollama model metadata",
    "GET /api/version": "ollama version",
    "POST /v1/logprobs": "per-token logprobs of GIVEN text, no generation",
    "POST /v1/perplexity": "perplexity of GIVEN text, no generation",
    "POST /v1/chat/prompt-ids": "rendered chat prompt and its token ids, no generation (PRM-S1 v2, #4354)",
}
RAW_KINDS = ("text_prompt", "raw_generate", "raw_sse", "raw_batch")
# Wires that carry ONE prompt and no conversation: ollama /api/generate takes `prompt` (apr accepts no
# Ollama `context` continuation). A multi-turn prompt on it would be asked as its LAST turn only -- a
# different question from the one its oracle answers with the full history (aprender-83's freeze sweep:
# ctl-recall-7 on /api/generate, apr correctly said "I do not have access to your past conversations").
SINGLE_PROMPT_KINDS = ("ollama_generate",)


def clip_head(s, n):
    """`s` cut to its first `n` chars, SAYING how many were cut (#4046: a silent cut reads as the whole text)."""
    return s if len(s) <= n else f"{s[:n]} … and {len(s) - n} more chars"


def clip_tail(s, n):
    """`s` cut to its last `n` chars, SAYING how many were dropped (#4046)."""
    return s if len(s) <= n else f"[{len(s) - n} earlier chars dropped] {s[-n:]}"


def history_refusal(route, prompt):
    """Why `route` cannot be asked `prompt` (a multi-turn prompt on a single-prompt wire), else None."""
    spec = GENERATION.get(route)
    turns = sum(1 for m in prompt.get("messages") or () if m.get("role") == "user")
    if spec and spec["kind"] in SINGLE_PROMPT_KINDS and turns > 1:
        return ("route %s takes one prompt and carries no conversation: a %d-turn prompt would be asked as "
                "its last turn only, a different question from the one its oracle answers" % (route, turns))
    return None

# #3962 B4: the ORACLE for each apr route. apr serve mounts ~11 generation routes; a comparator
# (llama-server) mounts two of them. A route is paired with the comparator route that asks the
# SAME question in the SAME representation, at the same mode:
#   the server applies the chat template  -> POST /v1/chat/completions (messages in)
#   a prompt rendered by the reference     -> POST /v1/completions      (the identical rendered text)
# Keyed by KIND, not by path, so a new route of a known wire is mapped the moment it is classified.
# A kind missing here is RED at the judge ("no oracle route mapped"), never a silent pass.
ORACLE_ROUTE_BY_KIND = {
    "chat_messages": "POST /v1/chat/completions",
    "ollama_chat": "POST /v1/chat/completions",
    "ollama_generate": "POST /v1/chat/completions",
    "openai_responses": "POST /v1/chat/completions",
    "anthropic_messages": "POST /v1/chat/completions",
    "text_prompt": "POST /v1/completions",
    "raw_generate": "POST /v1/completions",
    "raw_sse": "POST /v1/completions",
    "raw_batch": "POST /v1/completions",
}


def oracle_route(route):
    """The comparator route that answers `route`'s question, or None when none is mapped."""
    spec = GENERATION.get(route)
    return ORACLE_ROUTE_BY_KIND.get(spec["kind"]) if spec else None


def oracle_routes(_a=None):
    """The comparator route set, comma-joined, for `sweep --routes` (the cell never hand-lists it)."""
    print(",".join(sorted(set(ORACLE_ROUTE_BY_KIND.values()))))
    return 0


def classify(index):
    """Split a route index into generation / not_generation / unclassified."""
    gen, other, unclassified = [], [], []
    for r in index:
        if r in GENERATION:
            gen.append({"route": r, "kind": GENERATION[r]["kind"], "modes": list(GENERATION[r]["modes"])})
        elif r in NOT_GENERATION:
            other.append({"route": r, "why": NOT_GENERATION[r]})
        else:
            unclassified.append(r)
    return {"generation": gen, "not_generation": other, "unclassified": unclassified}


def index_from_doc(doc):
    routes = doc.get("routes") if isinstance(doc, dict) else None
    if not isinstance(routes, list) or not routes or not all(isinstance(r, str) for r in routes):
        return None, "GET / carries no `routes` list: the router serves no route index"
    return routes, None


def fetch_index(url, timeout=30):
    """The server's own route index from GET /, or (None, why)."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/", timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return None, "GET / answered HTTP %s: the router serves no route index" % exc.code
    except (urllib.error.URLError, OSError) as exc:
        return None, "GET / failed: %s" % exc
    try:
        doc = json.loads(body)
    except ValueError:
        return None, "GET / is not JSON (%r): the router serves no route index" % body[:80]
    return index_from_doc(doc)


class Fault(Exception):
    """The wire broke. `meta` and `text` carry whatever WAS read, so the row shows the evidence."""

    def __init__(self, why, meta=None, text=None):
        super().__init__(why)
        self.meta, self.text = meta or {}, text


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise Fault("http_%s: %s" % (exc.code, clip_head(exc.read().decode("utf-8", "replace"), 200)),
                    {"http": exc.code})
    except (urllib.error.URLError, OSError) as exc:
        raise Fault("unreachable: %s" % exc)


def _json(raw, what):
    try:
        return json.loads(raw)
    except ValueError:
        raise Fault("unparseable: %s is not JSON: %s" % (what, clip_head(repr(raw), 120)))


def _stream_verdict(parts, meta, terminal_what):
    """Shared stream rules: the terminal event must have arrived, and some content must have too."""
    text = "".join(parts)
    if meta["terminal"] is None:
        raise Fault("stream_truncated: %s after %d chunk(s)" % (terminal_what, meta["chunks"]), meta, text)
    if not text:
        raise Fault("stream_zero_deltas: %d chunk(s), none with content" % meta["chunks"], meta, text)
    return text, meta


def _openai_sse_chunk(chunk, field, parts, meta):
    meta["chunks"] += 1
    for ch in chunk.get("choices") or []:
        parts.append(((ch.get("delta") or {}).get("content") if field == "delta" else ch.get("text")) or "")
        if ch.get("finish_reason"):
            meta["finish_reason"] = ch["finish_reason"]


def read_openai_sse(lines, field):
    """OpenAI SSE: `data: {chunk}` lines, a chunk that carries finish_reason, then `data: [DONE]`."""
    parts, meta = [], {"chunks": 0, "terminal": None, "finish_reason": None}
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            meta["terminal"] = "[DONE]"
            break
        _openai_sse_chunk(_json(data, "an SSE chunk"), field, parts, meta)
    text, meta = _stream_verdict(parts, meta, "no `data: [DONE]`")
    if meta["finish_reason"] is None:
        raise Fault("stream_no_finish: no chunk carried finish_reason", meta, text)
    return text, meta


def read_named_sse(lines):
    """realizar SSE: `event: token` + `data: {"text": ...}`, then the terminal `event: done`."""
    parts, meta, event = [], {"chunks": 0, "terminal": None, "finish_reason": None}, None
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data = _json(line[5:].strip(), "an SSE data line")
            if event == "token":
                meta["chunks"] += 1
                parts.append(data.get("text") or "")
            elif event == "done":
                meta["terminal"] = "event: done"
                break
    return _stream_verdict(parts, meta, "no `event: done`")


def read_ndjson(lines, field):
    """ollama NDJSON: one object per line; the terminal object has `"done": true`."""
    parts, meta = [], {"chunks": 0, "terminal": None, "finish_reason": None}
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        obj = _json(line, "an NDJSON line")
        meta["chunks"] += 1
        parts.append(((obj.get("message") or {}).get("content") if field == "message" else obj.get("response")) or "")
        if obj.get("done") is True:
            meta["terminal"], meta["finish_reason"] = "done:true", obj.get("done_reason")
            break
    return _stream_verdict(parts, meta, 'no object with `"done": true`')


def _responses_sse_event(ev, data, parts, meta):
    if ev == "response.output_text.delta":
        meta["chunks"] += 1
        parts.append(data.get("delta") or "")
    elif ev == "response.completed":
        meta["terminal"] = "event: response.completed"
        meta["finish_reason"] = (data.get("response") or {}).get("status")
        return True
    return False


def read_responses_sse(lines):
    """OpenAI Responses SSE: `event: response.output_text.delta` then `event: response.completed`."""
    parts, meta, event = [], {"chunks": 0, "terminal": None, "finish_reason": None}, None
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            event = None
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data = _json(line[5:].strip(), "a Responses SSE data line")
            ev, event = event or data.get("type"), None
            if _responses_sse_event(ev, data, parts, meta):
                break
    return _stream_verdict(parts, meta, "no `event: response.completed`")


def _anthropic_sse_event(ev, data, parts, meta):
    if ev == "content_block_delta":
        meta["chunks"] += 1
        parts.append((data.get("delta") or {}).get("text") or "")
    elif ev == "message_delta":
        sr = (data.get("delta") or {}).get("stop_reason")
        if sr:
            meta["finish_reason"] = sr
    elif ev == "message_stop":
        meta["terminal"] = "event: message_stop"
        return True
    return False


def read_anthropic_sse(lines):
    """Anthropic Messages SSE: `content_block_delta` (`text_delta`), `message_delta`, `message_stop`."""
    parts, meta, event = [], {"chunks": 0, "terminal": None, "finish_reason": None}, None
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            event = None
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data = _json(line[5:].strip(), "an Anthropic SSE data line")
            ev, event = event or data.get("type"), None
            if _anthropic_sse_event(ev, data, parts, meta):
                break
    return _stream_verdict(parts, meta, "no `event: message_stop`")


def _split_system(messages):
    sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    non_sys = [{"role": m["role"], "content": m["content"]} for m in messages if m.get("role") != "system"]
    return "\n".join(sys_parts), non_sys


def request_body(kind, stream, messages, rendered, a):
    body = _base_body(kind, stream, messages, rendered, a)
    body.update(json.loads(getattr(a, "extra", "") or "{}"))
    return body


def _base_body(kind, stream, messages, rendered, a):
    samp = {"max_tokens": a.max_tokens, "temperature": a.temperature, "seed": a.seed}
    samp_tp = ({"max_tokens": a.max_tokens, "temperature": a.temperature}
               if getattr(a, "no_completions_seed", False) and a.temperature == 0 else samp)
    opts = {"temperature": a.temperature, "seed": a.seed, "num_predict": a.max_tokens}
    model = getattr(a, "model", "default") or "default"
    sys_text, non_sys = _split_system(messages)
    resp_body = {"model": model, "input": non_sys, "max_output_tokens": a.max_tokens, "stream": stream}
    if sys_text:
        resp_body["instructions"] = sys_text
    anth_body = {"model": model, "max_tokens": a.max_tokens, "messages": non_sys, "stream": stream}
    if sys_text:
        anth_body["system"] = sys_text
    return {
        "chat_messages": lambda: {"model": model, "messages": messages, "stream": stream, **samp},
        "text_prompt": lambda: {"model": model, "prompt": rendered, "stream": stream, **samp_tp},
        "raw_generate": lambda: {"prompt": rendered, "strategy": "greedy", **samp},
        "raw_sse": lambda: {"prompt": rendered, "strategy": "greedy", **samp},
        "raw_batch": lambda: {"prompts": [rendered], "strategy": "greedy", **samp},
        "ollama_chat": lambda: {"model": model, "messages": messages, "stream": stream, "options": opts},
        "ollama_generate": lambda: {"model": model, "prompt": messages[-1]["content"], "stream": stream,
                                    "options": opts},
        "openai_responses": lambda: resp_body,
        "anthropic_messages": lambda: anth_body,
    }[kind]()


def _read_openai_nonstream(kind, doc):
    ch = (doc.get("choices") or [{}])[0]
    text = (ch.get("message") or {}).get("content") if kind == "chat_messages" else ch.get("text")
    return text, ch.get("finish_reason")


def _read_responses_nonstream(doc):
    parts = [p.get("text") or "" for item in (doc.get("output") or []) if item.get("type") == "message"
             for p in (item.get("content") or []) if p.get("type") == "output_text"]
    return "".join(parts) or None, doc.get("status")


def _read_anthropic_nonstream(doc):
    parts = [b.get("text") or "" for b in (doc.get("content") or []) if b.get("type") == "text"]
    return "".join(parts) or None, doc.get("stop_reason")


_NONSTREAM_READERS = {
    "chat_messages": lambda d: _read_openai_nonstream("chat_messages", d),
    "text_prompt": lambda d: _read_openai_nonstream("text_prompt", d),
    "openai_responses": _read_responses_nonstream,
    "anthropic_messages": _read_anthropic_nonstream,
    "raw_generate": lambda d: (d.get("text"), None),
    "raw_batch": lambda d: (((d.get("results") or [{}])[0]).get("text"), None),
    "ollama_chat": lambda d: ((d.get("message") or {}).get("content"), d.get("done_reason")),
}


def read_nonstream(kind, doc):
    """(text, finish_reason) from a route's one JSON reply."""
    fn = _NONSTREAM_READERS.get(kind)
    return fn(doc) if fn else (doc.get("response"), doc.get("done_reason"))


_STREAM_READERS = {
    "chat_messages": lambda r: read_openai_sse(r, "delta"),
    "text_prompt": lambda r: read_openai_sse(r, "text"),
    "raw_sse": read_named_sse,
    "openai_responses": read_responses_sse,
    "anthropic_messages": read_anthropic_sse,
    "ollama_chat": lambda r: read_ndjson(r, "message"),
}


def _read_stream(kind, resp, meta):
    reader = _STREAM_READERS.get(kind, lambda r: read_ndjson(r, "response"))
    try:
        text, m = reader(resp)
    except Fault as f:
        f.meta = {**meta, **f.meta}
        raise
    except (OSError, ValueError) as exc:
        raise Fault("stream_truncated: the connection broke mid-stream: %s" % exc, meta)
    return text, {**meta, **m}


def one_request(base, route, kind, mode, messages, rendered, a):
    """One turn through one route. Returns (text, meta); raises Fault when the wire breaks."""
    stream = mode == "stream"
    resp = _post(base.rstrip("/") + route.split(" ", 1)[1], request_body(kind, stream, messages, rendered, a),
                 a.timeout)
    meta = {"http": resp.status}
    with resp:
        if stream:
            return _read_stream(kind, resp, meta)
        doc = _json(resp.read().decode("utf-8", "replace"), "the response body")
    text, finish = read_nonstream(kind, doc)
    meta.update({"chunks": None, "terminal": None, "finish_reason": finish})
    if not text:
        raise Fault("empty_text: HTTP 200 and no text in the route's reply field", meta, text)
    return text, meta


def render(render_url, messages, thinking, timeout):
    """llama.cpp's own rendering of the conversation, generation prompt included."""
    resp = _post(render_url.rstrip("/") + "/apply-template",
                 {"messages": messages, "chat_template_kwargs": {"enable_thinking": thinking == "on"}}, timeout)
    with resp:
        doc = _json(resp.read().decode("utf-8", "replace"), "the /apply-template body")
    if not isinstance(doc.get("prompt"), str) or not doc["prompt"]:
        raise Fault("the renderer returned no prompt")
    return doc["prompt"]


def _completions_seed_refusal(a):
    if not (getattr(a, "no_completions_seed", False) and a.route == "POST /v1/completions"):
        return None
    if a.temperature != 0:
        return ("route POST /v1/completions cannot omit seed at temperature=%s "
                "(only greedy temperature=0 is allowed without seed)" % a.temperature)
    extra = json.loads(getattr(a, "extra", "") or "{}")
    if "seed" in extra:
        return "route POST /v1/completions cannot pass seed via --extra when --no-completions-seed is set"
    return None


def _drive_refusal(a, spec, prompt):
    if spec is None:
        return "route %s is not classified as a generation route" % a.route
    if a.mode not in spec["modes"]:
        return "route %s does not support mode %s (its wire: %s)" % (a.route, a.mode, "/".join(spec["modes"]))
    why = history_refusal(a.route, prompt) or _completions_seed_refusal(a)
    if why:
        return why
    raw = spec["kind"] in RAW_KINDS
    if raw and not a.render_url:
        return ("route %s takes a raw prompt and no reference renderer was given: "
                "unrendered text would ask a different question" % a.route)
    return None


def _run_turns(a, spec, raw, users, history, rep, out, turns):
    for u in users:
        history.append(u)
        rendered = None
        if raw:
            try:
                rendered = render(a.render_url, history, a.thinking, a.timeout)
            except Fault as exc:
                out["refused"] = "the reference renderer failed: %s" % exc
                return 4
            rep["rendered_prompts"].append(hashlib.sha256(rendered.encode()).hexdigest())
        text, meta = one_request(a.url, a.route, spec["kind"], a.mode, history, rendered, a)
        rep.update(meta)
        turns.append(text)
        history.append({"role": "assistant", "content": text})
    return 0


def _finish_drive(path, out, rc):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    return rc


def _apply_fault(out, rep, f, turns):
    rep.update(f.meta)
    out["protocol_fault"] = str(f)
    if f.text:
        out["partial_text"] = f.text
    if turns:
        out["turns"] = turns


def _stamp_sampling_control(a, spec, rep):
    if getattr(a, "no_completions_seed", False) and a.route == "POST /v1/completions":
        rep["seed_control"] = "seed not sent, greedy"
    elif spec["kind"] in ("openai_responses", "anthropic_messages"):
        rep["sampling_control"] = "temperature and seed not sent: the route refuses them, apr uses its defaults"


def drive(a):
    prompt = json.load(open(a.prompt_file))
    spec = GENERATION.get(a.route)
    rep = {"route": a.route, "mode": a.mode, "device": a.device or None,
           "thinking_requested": a.thinking,
           "thinking_control": "none: apr serve reads no per-request thinking toggle on any router",
           "http": None, "chunks": None, "terminal": None, "finish_reason": None, "rendered_prompts": []}
    out = {"text": None, "protocol_fault": None, "refused": None, "reported": rep}
    refused = _drive_refusal(a, spec, prompt)
    if refused:
        out["refused"] = refused
        return _finish_drive(a.out, out, 4)
    _stamp_sampling_control(a, spec, rep)
    raw = spec["kind"] in RAW_KINDS
    users = [m for m in prompt["messages"] if m.get("role") == "user"]
    history = [m for m in prompt["messages"] if m.get("role") == "system"]
    turns = []
    try:
        rc = _run_turns(a, spec, raw, users, history, rep, out, turns)
        if rc:
            return _finish_drive(a.out, out, rc)
    except Fault as f:
        _apply_fault(out, rep, f, turns)
        return _finish_drive(a.out, out, 3)
    out["text"] = turns[-1]
    if len(users) > 1:
        out["turns"] = turns
    return _finish_drive(a.out, out, 0)


def plan(a):
    if a.url:
        index, why = fetch_index(a.url)
    else:
        try:
            index, why = index_from_doc(json.load(open(a.index_file)))
        except (OSError, ValueError) as exc:
            index, why = None, "index file unreadable: %s" % exc
    if index is None:
        print(json.dumps({"index": None, "no_route_index": why}))
        return 1
    p = classify(index)
    p["index"] = index
    print(json.dumps(p))
    return 1 if p["unclassified"] else 0


MODE_VERB = {"nonstream": "serve run", "stream": "serve stream"}


def slug(route):
    return "".join(c if c.isalnum() else "_" for c in route).strip("_")


def _load_plan_routes(a):
    if a.routes:
        p = classify(a.routes.split(","))
        p["index"], p["pinned"] = None, True
        return p
    index, why = fetch_index(a.url)
    if index is None:
        return {"index": None, "no_route_index": why, "generation": [], "not_generation": [], "unclassified": []}
    p = classify(index)
    p["index"] = index
    return p


def _plan_cells_for_prompt(p, prompt_dir, pid, verbs):
    prompt = json.load(open("%s/prompt-%s.json" % (prompt_dir, pid)))
    out = []
    for g in p["generation"]:
        if not history_refusal(g["route"], prompt):
            out += [{"route": g["route"], "mode": m, "prompt_id": pid}
                    for m in g["modes"] if MODE_VERB[m] in verbs]
    return out


def _init_sweep_plan(a):
    p = _load_plan_routes(a)
    p["prompts"] = [json.loads(x) for x in open(a.prompt_list) if x.strip()]
    planned = []
    for pid, verbs in p["prompts"]:
        planned += _plan_cells_for_prompt(p, a.prompt_dir, pid, verbs)
    p["planned"], p["complete"] = planned, False
    return p


def _drive_sweep_cell(a, g, mode, pid):
    out = "%s/%s-%s-%s.json" % (a.out_dir, slug(g["route"]), mode, pid)
    ns = argparse.Namespace(url=a.url, route=g["route"], mode=mode,
                            prompt_file="%s/prompt-%s.json" % (a.prompt_dir, pid),
                            max_tokens=int(open("%s/maxtok-%s.txt" % (a.prompt_dir, pid)).read()),
                            temperature=a.temperature, seed=a.seed, thinking=a.thinking,
                            render_url=a.render_url, device=a.device, timeout=a.timeout, out=out,
                            extra=a.extra, model=a.model,
                            no_completions_seed=a.no_completions_seed)
    try:
        rc = drive(ns)
    except Exception as exc:  # a driver bug must still leave a row, never a gap
        rc = 3
        json.dump({"text": None, "refused": None, "reported": {"route": g["route"], "mode": mode},
                   "protocol_fault": "driver_crash: %s: %s" % (type(exc).__name__, exc)}, open(out, "w"))
    return {"route": g["route"], "mode": mode, "prompt_id": pid, "out": out, "rc": rc}


def sweep(a):
    """Every (route, mode, prompt) of one server, written as one JSON per cell plus plan.json.

    The route set is the server's own index unless --routes pins it (a comparator: llama-server
    and ollama are asked only their OpenAI chat route, which is what they share with apr).
    A cell whose driver dies still leaves no silent gap: `rows` turns a missing file into a row.
    """
    p = _init_sweep_plan(a)
    cells, not_applicable = [], []
    # #4341: the plan is on disk BEFORE the first request and rewritten after every cell, so a
    # sweep its timeout kills keeps every row it finished; `rows` refuses only the cells never driven.
    save_plan(a.out_dir, p, cells, not_applicable)
    for pid, verbs in p["prompts"]:
        prompt = json.load(open("%s/prompt-%s.json" % (a.prompt_dir, pid)))
        for g in p["generation"]:
            why = history_refusal(g["route"], prompt)
            if why:
                not_applicable.append({"route": g["route"], "prompt_id": pid, "why": why})
                continue
            for mode in g["modes"]:
                if MODE_VERB[mode] not in verbs:
                    continue
                cells.append(_drive_sweep_cell(a, g, mode, pid))
                save_plan(a.out_dir, p, cells, not_applicable)
    p["complete"] = True
    save_plan(a.out_dir, p, cells, not_applicable)
    return 0


def save_plan(out_dir, p, cells, not_applicable):
    """plan.json via rename, so a kill mid-write leaves the previous plan, never a torn one."""
    p["cells"], p["not_applicable"] = cells, not_applicable
    tmp = "%s/plan.json.tmp" % out_dir
    with open(tmp, "w") as fh:
        json.dump(p, fh, indent=1)
    os.replace(tmp, "%s/plan.json" % out_dir)


def _fault_file(out_dir, route, mode, pid, why):
    f = "%s/%s-%s-%s.fault.json" % (out_dir, slug(route), mode, pid)
    json.dump({"text": None, "refused": None, "protocol_fault": why,
               "reported": {"route": route, "mode": mode}}, open(f, "w"))
    return f


def _emit_plan_faults(p, prompts, out_dir, emit):
    for pid, verbs in prompts:
        for mode, verb in MODE_VERB.items():
            if verb not in verbs:
                continue
            if p.get("no_route_index"):
                emit(pid, verb, mode, "GET /", 3,
                     _fault_file(out_dir, "GET /", mode, pid, "no_route_index: " + p["no_route_index"]), None)
            for r in p.get("unclassified") or []:
                emit(pid, verb, mode, r, 3, _fault_file(out_dir, r, mode, pid,
                     "unclassified_route: %s is mounted (GET / lists it) and no CRUX table knows its wire; "
                     "classify it in scripts/lib/crux_serve_routes.py" % r), None)


def _emit_cells(p, emit):
    for c in p.get("cells") or []:
        refused = None
        if c["rc"] == 4:
            try:
                refused = json.load(open(c["out"])).get("refused") or "refused"
            except (OSError, ValueError):
                refused = "refused"
        emit(c["prompt_id"], MODE_VERB[c["mode"]], c["mode"], c["route"],
             None if refused else c["rc"], None if refused else c["out"], refused)


def _emit_missing_plan(a, prompts, emit):
    why = a.cell_why or "the serve sweep wrote no plan.json (it did not run, or died before the end)"
    for pid, verbs in prompts:
        for mode, verb in MODE_VERB.items():
            if verb in verbs:
                emit(pid, verb, mode, None, None, None, why)


def _append_manifest(a, p, emitted):
    with open(a.manifest, "a") as fh:
        for r in emitted:
            fh.write(json.dumps(r) + "\n")
        if p is not None and a.engine == "apr":
            fh.write(json.dumps({"kind": "serve_routes", "engine": a.engine, "model_sha256": a.sha, "host": a.host,
                                 "backend": a.backend, "index": p.get("index"),
                                 "no_route_index": p.get("no_route_index"),
                                 "generation": p.get("generation"), "not_generation": p.get("not_generation"),
                                 "unclassified": p.get("unclassified")}) + "\n")


def _emit_incomplete(a, p, emit):
    done = {(c["route"], c["mode"], c["prompt_id"]) for c in p.get("cells") or []}
    left = [c for c in p.get("planned") or [] if (c["route"], c["mode"], c["prompt_id"]) not in done]
    why = a.cell_why or ("the serve sweep was killed before this cell ran (%d of %d driven)"
                         % (len(done), len(p.get("planned") or [])))
    for c in left:
        emit(c["prompt_id"], MODE_VERB[c["mode"]], c["mode"], c["route"], None, None, why)


def rows(a):
    """Manifest rows (row contract v1 + `route`, `mode`) from one sweep's plan.json.

    RED BY CONSTRUCTION, never by omission. Every serve prompt × both serve verbs gets a row
    naming the fault when the surface itself could not be covered:
      no plan at all        the sweep never ran (the cell was not had, or it died): a refused row
      no_route_index        GET / gave no index: rc 3, protocol_fault, text null
      unclassified_route    an indexed route no table knows: rc 3, protocol_fault, text null
    so a judge that ignores `protocol_fault` still sees no text, and cannot score it right.
    """
    prompts = [json.loads(x) for x in open(a.prompt_list) if x.strip()]
    base = {"kind": "gen", "engine": a.engine, "model_sha256": a.sha, "host": a.host,
            "thinking": a.thinking, "backend": a.backend}
    emitted = []

    def emit(pid, verb, mode, route, rc, stdout, refused):
        if a.cell_fault:
            rc, refused = None, a.cell_fault
        emitted.append({**base, "prompt_id": pid, "verb": verb, "mode": mode, "route": route,
                        "rc": rc, "stdout": stdout, "stderr": None, "refused": refused})

    try:
        p = json.load(open("%s/plan.json" % a.out_dir))
    except (OSError, ValueError):
        _emit_missing_plan(a, prompts, emit)
        p = None
    if p is not None:
        _emit_plan_faults(p, prompts, a.out_dir, emit)
        _emit_cells(p, emit)
        if p.get("complete") is False:
            _emit_incomplete(a, p, emit)
    _append_manifest(a, p, emitted)
    return 0


def add_sampling(sp):
    sp.add_argument("--temperature", type=float, default=0.0)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--thinking", choices=["off", "on"], default="off")
    sp.add_argument("--render-url", default="")
    sp.add_argument("--device", default="")
    sp.add_argument("--timeout", type=float, default=600)
    sp.add_argument("--model", default="default", help="the request's `model` field (ollama needs its import name)")
    sp.add_argument("--extra", default="{}", help="JSON merged into every request body (keep_alive, chat_template_kwargs)")
    sp.add_argument("--no-completions-seed", action="store_true",
                    help="omit seed on POST /v1/completions at temperature 0 (greedy) only; refuses non-zero temperature")


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--url")
    g.add_argument("--index-file")
    d = sub.add_parser("drive")
    d.add_argument("--url", required=True)
    d.add_argument("--route", required=True)
    d.add_argument("--mode", required=True, choices=["nonstream", "stream"])
    d.add_argument("--prompt-file", required=True, help="one v2 prompt entry (needs `messages`)")
    d.add_argument("--max-tokens", type=int, required=True)
    d.add_argument("--out", required=True)
    add_sampling(d)
    s = sub.add_parser("sweep")
    s.add_argument("--url", required=True)
    s.add_argument("--routes", default="", help="comma list pinning the routes (comparators); default: GET / index")
    s.add_argument("--prompt-list", required=True, help='JSONL of [prompt_id, [verbs]]')
    s.add_argument("--prompt-dir", required=True, help="holds prompt-<id>.json and maxtok-<id>.txt")
    s.add_argument("--out-dir", required=True)
    add_sampling(s)
    r = sub.add_parser("rows")
    for f in ("--out-dir", "--prompt-list", "--manifest", "--engine", "--sha", "--host", "--backend"):
        r.add_argument(f, required=True)
    r.add_argument("--thinking", default="off")
    r.add_argument("--cell-why", default="")
    r.add_argument("--cell-fault", default="", help="the cell ran but broke its contract (a failed teardown): every row RED")
    sub.add_parser("oracle-routes", help="the comparator routes every apr route is judged against (#3962 B4)")
    a = ap.parse_args(argv)
    return {"plan": plan, "drive": drive, "sweep": sweep, "rows": rows,
            "oracle-routes": oracle_routes}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
