#!/usr/bin/env python3
"""The PRODUCER of the model ladder receipt's `cells[]` (#3712 row B, ont:release/row for #3715).

scripts/lib/model_ladder_cells.py JUDGES cells; until this file nothing WROTE them, so the judge sat
NOT ARMED on every receipt ever made (measured 2026-09-22: 0.68.1/0.68.2/0.69.1, no `cells` key). This
module closes that loop. It is driven by scripts/model_ladder.sh and has two halves:

  enrich   every inventory row gains the terms the judge derives the owed set from -- arch,
           context_length, the chat template's thinking evidence, and the memory terms -- read from
           the FILE HEADER (`apr inspect --json`), never from the file name. Cheap: runs every time.
  measure  every owed (model, verb, thinking, rung) cell is RUN on the accelerator and recorded as one
           row. Expensive (a 148k-token prefill per long cell), so model_ladder.sh runs it only under
           --cells / MODEL_LADDER_CELLS=1: nightly and release-train scale ("anything huge, must be
           nightly only", operator 2026-09-23).

THE OWED SET IS THE JUDGE'S. `owed_rungs` and `expected_modes` are imported from the judge's module,
not re-derived, so the producer can never measure a set the judge does not demand (or skip one it does).

WHAT A ROW CLAIMS IS WHAT WAS MEASURED, and an unmeasured field is null, never a guess:
  * backend/fallback come from apr's own envelope (`backend.ran`/`backend.fell_back` for run, the chat
    epilogue for chat, `used_gpu` in a serve body, the JSON document's `backend.ran`/`backend.fell_back`
    for code, #3719). Where apr's envelope says `backend: null` (nothing measured), the row carries
    backend null -- the judge reads that as "not a pass", and the gap stays visible.
  * prompt_tokens is apr's count. chat and code print none, so those rows carry the count `apr run`
    measured for the IDENTICAL prompt text, named in `prompt_tokens_source`; a chat template only
    ever ADDS tokens to that, so it is a floor, never an overstatement.
  * a pass needs the answer to contain a NEEDLE planted at the START of the prompt. A model that
    ignored the first 147k tokens cannot pass a 148k rung by answering "Paris".
  * a pre-load capacity refusal (`GPU capacity refused: ... = N MiB, against F MiB free of T MiB`) is
    a `refused` row carrying apr's OWN arithmetic as required_bytes/available_bytes; the judge then
    decides whether it is an honest "cannot fit this host" or a co-tenant (RED).
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_ladder_cells as J  # noqa: E402  (the judge: one owed-set enumeration, not two)

MIB = 1024 * 1024
NEEDLE_WORD = "TANGERINE-4417"
QUESTION = ("Question: what is the passphrase stated in the very first line of this message? "
            "Reply with the passphrase only.")
FILLER = "Log entry {n:06d}: the ferry left the harbour on time and the weather stayed calm.\n"
CAPACITY_RE = re.compile(r"=\s*([0-9.]+)\s*MiB,\s*against\s*([0-9.]+)\s*MiB free of\s*([0-9.]+)\s*MiB")


# ---------------------------------------------------------------------------------------- enrich
def _num(md, key):
    v = md.get(key)
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def thinking_evidence(tmpl):
    """-> (markers, generation_opens_think). #3723's inputs, from the template text itself."""
    if tmpl is None:
        return None, False
    markers = [m for m in ("enable_thinking", "<think>", "</think>") if m in tmpl]
    gen = tmpl.split("add_generation_prompt", 1)[1] if "add_generation_prompt" in tmpl else ""
    # The generation prompt OPENS a think block unconditionally when it emits <think> and no
    # enable_thinking switch exists anywhere to turn it off.
    return markers, ("<think>" in gen and "enable_thinking" not in tmpl)


def kv_bytes_per_token_f32(md, arch):
    """capacity.rs's term: 2 (K,V) x kv heads x head dim x 4 B, over the layers that HAVE a KV cache
    (a hybrid's full-attention layers only). None when any number is absent from the header."""
    p = f"{arch}."
    layers, kvh = _num(md, p + "block_count"), _num(md, p + "attention.head_count_kv")
    heads, emb = _num(md, p + "attention.head_count"), _num(md, p + "embedding_length")
    kl = _num(md, p + "attention.key_length") or (emb // heads if emb and heads else None)
    vl = _num(md, p + "attention.value_length") or kl
    interval = _num(md, p + "full_attention_interval")
    if None in (layers, kvh, kl, vl):
        return None
    attn_layers = layers // interval if interval else layers
    return attn_layers * kvh * (kl + vl) * 4


def inventory_terms(inspect, file_bytes):
    """The fields model_ladder_cells.judge derives the owed set from, from `apr inspect --json`."""
    md = (inspect or {}).get("metadata") or {}
    arch = md.get("general.architecture")
    if not arch and (inspect or {}).get("architecture") not in (None, "", "unknown"):
        arch = inspect["architecture"]
    tmpl = md.get("tokenizer.chat_template")
    markers, opens = thinking_evidence(tmpl)
    modes = J.expected_modes(markers, opens)
    return {
        "arch": arch or None,
        "quant": md.get("general.file_type"),
        "context_length": _num(md, f"{arch}.context_length") if arch else None,
        "thinking_markers": markers,
        "generation_opens_think": opens,
        "thinking_modes": sorted(modes) if modes else None,
        "chat_template_sha256": hashlib.sha256(tmpl.encode()).hexdigest() if tmpl is not None else None,
        "weights_bytes": file_bytes,
        "kv_bytes_per_token": kv_bytes_per_token_f32(md, arch) if arch else None,
        "kv_dtype": "f32",
        # NOT measured: apr computes its workspace inside the load path and prints it only in a
        # refusal. Null keeps every cell owed in full (the judge's rule), so apr's own pre-load
        # arithmetic -- recorded on a refused row -- decides fit, never a number made up here.
        "workspace_bytes": None,
    }


def gpu_memory():
    """-> (total_bytes, free_bytes). A discrete GPU per nvidia-smi; a unified-memory GPU (GB10, where
    nvidia-smi says [N/A]) per /proc/meminfo, as capacity.rs's DeviceMemory::Unified does."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.splitlines()[0]
        t, f = (int(x.strip()) * MIB for x in out.split(","))
        return t, f
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        pass
    try:
        mi = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        kb = lambda k: int(mi[k].split()[0]) * 1024  # noqa: E731
        return kb("MemTotal"), kb("MemAvailable")
    except (OSError, KeyError, ValueError):
        return None, None


GIB = 1024 * MIB


class Admit:
    """Per-cell memory admission (#6211). A 27B cell is a multi-GB `apr serve`/`apr run`; started while the host
    is short of memory or while another runner job is live, it swaps the host under that job (gx10 swap 99%,
    0.71.3 ladder). Before EACH cell: the host's free memory must cover the cell's own arithmetic plus a
    headroom, swap in use must be under a cap, and no runner job other than our own ancestors may be live.
    Any answer the probe cannot give is a no: an unmeasured host never admits. A refused cell is recorded
    `not_measured` with the reason and is NOT run; the judge reads that as not a pass (nightly LAB lane)."""

    def __init__(self, a):
        self.on = a.admit
        self.headroom, self.swap_pct, self.max_jobs = a.admit_headroom_gib * GIB, a.admit_swap_pct, a.admit_runner_jobs
        self.probe_file, self.rung_tok = a.admit_probe_file, {}

    @staticmethod
    def _ancestors():
        pids, p = set(), os.getpid()
        while p > 1 and p not in pids:
            pids.add(p)
            try:
                p = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                break
        return pids

    @classmethod
    def _runner_jobs(cls):
        mine, n = cls._ancestors(), 0
        for d in os.listdir("/proc"):
            if d.isdigit() and int(d) not in mine:
                try:
                    n += open(f"/proc/{d}/comm").read().strip() == "Runner.Worker"
                except OSError:
                    pass
        return n

    def host(self):
        """-> {mem_available, swap_total, swap_free, runner_jobs}; a key is None when unreadable."""
        if self.probe_file:
            return json.load(open(self.probe_file))
        h = {"mem_available": None, "swap_total": None, "swap_free": None, "runner_jobs": None}
        try:
            mi = dict(l.split(":", 1) for l in open("/proc/meminfo"))
            for k, key in (("MemAvailable", "mem_available"), ("SwapTotal", "swap_total"), ("SwapFree", "swap_free")):
                h[key] = int(mi[k].split()[0]) * 1024
            h["runner_jobs"] = self._runner_jobs()
        except (OSError, KeyError, ValueError):
            pass
        return h

    def check(self, item, tok, rid, verb):
        """-> None to run the cell, else the reason it is deferred. A serve cell is judged once, for the whole
        serve (check_serve); here a non-serve cell notes its rung's token count for that."""
        self.rung_tok[rid] = tok
        return None if (not self.on or verb == "serve") else self.admit(item, tok)

    def check_serve(self, item, rids):
        """ONE answer for the model's single resident serve, at the largest rung it will answer. Asking again
        per cell would count our own resident serve as external load and defer cells the host can take."""
        return self.admit(item, max(self.rung_tok.get(r) or 0 for r in rids)) if self.on else None

    @staticmethod
    def need(item, tok):
        """Weights + KV for tok tokens (+ workspace when measured; the headroom covers the rest). None = unmeasured."""
        w, kv = item.get("weights_bytes"), item.get("kv_bytes_per_token")
        return None if w is None or kv is None else int(w) + int(kv) * int(tok or 0) + int(item.get("workspace_bytes") or 0)

    def admit(self, item, tok):
        h = self.host()
        if any(h.get(k) is None for k in ("mem_available", "swap_total", "swap_free", "runner_jobs")):
            return "admission: host memory or runner jobs unreadable, so nothing is admitted"
        need = self.need(item, tok)
        return "admission: cell need unmeasured (weights or KV term missing), so it is not admitted" if need is None else self.refusal(h, need)

    def refusal(self, h, need):
        if h["runner_jobs"] > self.max_jobs:
            return f"admission: {h['runner_jobs']} live runner job(s) on this host (max {self.max_jobs})"
        used = (h["swap_total"] - h["swap_free"]) * 100 // h["swap_total"] if h["swap_total"] else 0
        if used > self.swap_pct:
            return f"admission: swap {used}% in use (max {self.swap_pct}%)"
        if h["mem_available"] < need + self.headroom:
            return f"admission: {h['mem_available']} B available < cell need {need} B + headroom {self.headroom} B"
        return None


def defer(row, why):
    """The cell is not run: recorded, with the reason, as not_measured."""
    row["verdict"], row["reason"] = "not_measured", why
    return row


# --------------------------------------------------------------------------------------- measure
def build_prompt(tokens, chars_per_token):
    """A prompt of at least `tokens` tokens at the given density: the needle FIRST, then filler, then
    the question LAST, so the answer is only reachable across the whole context."""
    head = f"The passphrase is {NEEDLE_WORD}. Remember it.\n"
    body, n = [head], 0
    size, want = len(head) + len(QUESTION), int(tokens * chars_per_token * 1.01)
    while size < want:
        line = FILLER.format(n=n)
        body.append(line); size += len(line); n += 1
    body.append(QUESTION)
    return "".join(body)


def split_thinking(text):
    """-> (answer, think_closed). think_closed is None when no think block was opened at all."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip(), True
    if "<think>" in text:
        return "", False
    return text.strip(), None


def refusal(stderr):
    """apr's own pre-load arithmetic, if this was a capacity refusal -> (required, available, total)."""
    if "capacity refused" not in stderr:
        return None
    m = CAPACITY_RE.search(stderr)
    if not m:
        return (None, None, None)
    return tuple(int(float(x) * MIB) for x in m.groups())


class Runner:
    """Runs apr under the fleet GPU lock: `flock -E 75 -w WAIT LOCK choom -n 1000 -- apr ...`."""

    def __init__(self, apr, lock, wait, timeout):
        self.apr, self.lock, self.wait, self.timeout = apr, lock, wait, timeout

    def argv(self, args):
        pre = ["flock", "-E", "75", "-w", str(self.wait), self.lock, "choom", "-n", "1000", "--"] if self.lock else []
        return pre + [self.apr] + args

    def call(self, args, stdin=None):
        try:
            p = subprocess.run(self.argv(args), input=stdin, capture_output=True, text=True, timeout=self.timeout)
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            return 124, "", f"timed out after {self.timeout} s"


def base_row(item, verb, mode, rid, max_tokens):
    return {"sha256": item["sha256"], "file": item["file"], "verb": verb, "thinking": mode, "context": rid,
            "prompt_tokens": None, "max_tokens": max_tokens, "think_closed": None, "answer_chars": 0,
            "ttft_ms": None, "required_bytes": None, "available_bytes": None, "verdict": "fail",
            "backend": None, "fallback": None, "rc": None, "reason": ""}


def fail_reason(row, rc, answer, closed, stderr):
    """Why a measured answer is not a pass, or None when it is one."""
    if rc != 0:
        return f"rc {rc}: " + (stderr.strip().splitlines()[-1] if stderr.strip() else "no stderr")
    if closed is False:
        return f"thinking never closed within max_tokens {row['max_tokens']}: no </think> in the output"
    if NEEDLE_WORD not in answer:
        return f"answer does not contain the needle planted at token 0: {answer[:120]!r}" + (f" ... and {len(answer) - 120} more chars" if len(answer) > 120 else "")
    return None


def finish(row, rc, text, stderr):
    """Shared verdict: refusal, failure, or a pass that must contain the needle."""
    row["rc"] = rc
    ref = refusal(stderr)
    if rc != 0 and ref is not None:
        row["verdict"], row["required_bytes"], row["available_bytes"] = "refused", ref[0], ref[1]
        row["reason"] = stderr.strip().splitlines()[-1] if stderr.strip() else "capacity refused"
        return row
    answer, closed = split_thinking(text or "")
    row["answer_chars"], row["think_closed"] = len(answer), closed
    reason = fail_reason(row, rc, answer, closed, stderr)
    if reason is None:
        row["verdict"], reason = "pass", "ok"
    row["reason"] = reason
    return row


def measure_run(R, path, prompt_file, mode, max_tokens, row):
    rc, out, err = R.call(["run", path, "--input", prompt_file, "--thinking", mode, "--format", "json",
                           "--max-tokens", str(max_tokens), "--gpu"])
    env = {}
    try:
        env = json.loads(out) if rc == 0 else {}
    except json.JSONDecodeError:
        err += " | stdout was not the --format json envelope"
        rc = rc or 3
    be = env.get("backend") or {}
    row["prompt_tokens"] = env.get("prompt_tokens")
    row["backend"] = {"gpu": "cuda", "cpu": "cpu"}.get(be.get("ran"))
    row["fallback"] = be.get("fell_back")
    return finish(row, rc, env.get("text", ""), err)


def measure_chat(R, path, prompt, mode, max_tokens, row):
    one_line = " ".join(prompt.split("\n"))  # chat reads ONE turn per line
    rc, out, err = R.call(["chat", path, "--json", "--max-tokens", str(max_tokens), "--thinking", mode, "--gpu"],
                          stdin=one_line + "\n/exit\n")
    text, env = [], {}
    for line in out.splitlines():
        try:
            d = json.loads(line)
            if isinstance(d, dict) and "backend" in d:
                env = d; continue
        except json.JSONDecodeError:
            pass
        text.append(line)
    be = env.get("backend") or {}
    row["backend"] = {"gpu": "cuda", "cpu": "cpu"}.get(be.get("ran"))
    row["fallback"] = be.get("fell_back")
    return finish(row, rc, "\n".join(text), err)


def measure_code(R, path, prompt, mode, max_tokens, row):
    rc, out, err = R.call(["code", "--model", path, "-p", "--output-format", "json", "--thinking", mode,
                           "--max-tokens", str(max_tokens), "--gpu"], stdin=prompt)
    try:
        doc = json.loads(out)
    except json.JSONDecodeError:
        doc, rc = {}, rc or 3
    doc = doc if isinstance(doc, dict) else {}
    text = doc.get("result", "") if rc == 0 else ""
    # #3719: the envelope's backend is {requested, ran, fell_back}, or null when nothing was measured.
    be = doc.get("backend") or {}
    row["backend"] = {"gpu": "cuda", "cpu": "cpu"}.get(be.get("ran"))
    row["fallback"] = be.get("fell_back")
    return finish(row, rc, text, err)


class Serve:
    """One `apr serve run` per model; killed by its RECORDED pid (its own process group), never by pattern."""

    def __init__(self, R, path, ceiling_s):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.log = open(os.devnull, "w")
        self.proc = subprocess.Popen(R.argv(["serve", "run", path, "--port", str(self.port), "--gpu"]),
                                     stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        self.up = self._wait(ceiling_s)
        self.model = self._served_model() if self.up else None

    def _served_model(self):
        """The name this serve answers to: any other is a 404 (#8766), so there is no default."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=30) as r:
                mid = json.loads(r.read())["data"][0]["id"]
                return mid if isinstance(mid, str) and mid.strip() else None
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
            return None

    def _wait(self, ceiling_s):
        end = time.time() + ceiling_s
        while time.time() < end and self.proc.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2); return True
            except (urllib.error.URLError, OSError):
                time.sleep(1)
        return False

    def ask(self, prompt, mode, max_tokens, timeout):
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                           "stream": False, "chat_template_kwargs": {"enable_thinking": mode == "on"}}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return 0, json.loads(r.read()), ""
        except urllib.error.HTTPError as e:
            return e.code, {}, e.read().decode(errors="replace")
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
            return 1, {}, str(e)

    def close(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL); self.proc.wait(10)
        self.log.close()


def measure_serve(S, prompt, mode, max_tokens, row, timeout):
    if not S.up:
        row["rc"], row["reason"] = 1, "apr serve never answered /health"
        return row
    if not S.model:
        row["rc"], row["reason"] = 1, "apr serve did not name the model it serves (GET /v1/models)"
        return row
    rc, body, err = S.ask(prompt, mode, max_tokens, timeout)
    msg = ((body.get("choices") or [{}])[0].get("message") or {})
    text = msg.get("content") or ""
    if msg.get("reasoning_content"):
        text = f"<think>{msg['reasoning_content']}</think>{text}"
    row["prompt_tokens"] = (body.get("usage") or {}).get("prompt_tokens")
    ug = body.get("used_gpu")
    row["backend"] = None if ug is None else ("cuda" if ug else "cpu")
    row["fallback"] = None if ug is None else (not ug)
    return finish(row, rc, text, err)


def cells_for(item, L, rungs_doc):
    """[(rid, tokens, mode, verb)] this item owes -- the judge's own enumeration."""
    C = L.get("cells") or {}
    why = []
    rungs, consumer_max, rc = J.load_rungs(rungs_doc, why.append)
    if rc:
        # The judge FAILs this rungs file by name; measuring an empty or partial owed set against it would
        # print "0 row(s)" as if nothing were owed (quorum 2, #3715).
        raise SystemExit("cells: refused -- " + "; ".join(why))
    modes = J.expected_modes(item.get("thinking_markers"), bool(item.get("generation_opens_think")))
    modes = sorted(modes or {"on", "off"})
    out = []
    for rid, tok in J.owed_rungs(item, rungs, C.get("long_rungs_for") or {}, consumer_max):
        for verb in C.get("verbs") or []:
            for mode in modes:
                out.append((rid, tok, mode, verb))
    return out


def borrow_count(row, measured):
    """chat, code and serve print no prompt count: carry `apr run`'s count for the IDENTICAL prompt text."""
    if row["prompt_tokens"] is None and measured:
        row["prompt_tokens"] = measured
        row["prompt_tokens_source"] = "apr run, identical prompt text (this verb prints no count)"
    return row


def measure_run_sized(R, path, pf, prompt, target, density, cell):
    """`apr run` until its prompt reaches the rung: the first rung's density is a guess; apr's count corrects it.
    -> (row, prompt, density)"""
    item, mode, rid, budget = cell
    for _attempt in range(3):
        row = measure_run(R, path, pf, mode, budget, base_row(item, "run", mode, rid, budget))
        pt = row["prompt_tokens"]
        if not pt:
            break
        density = max(1.0, len(prompt) / pt)
        if pt >= target:
            break
        prompt = build_prompt(target, density)
        open(pf, "w").write(prompt)
    return row, prompt, density


def cell_prompt(item, a, cell, density):
    """-> (answer budget, prompt tokens aimed at, the prompt, the file it is written to)"""
    rid, tok, mode = cell
    ctx = item.get("context_length")
    budget = a.max_tokens_thinking if mode == "on" else a.max_tokens
    target = min(tok, int(ctx) - budget - 1) if ctx else tok
    prompt = build_prompt(target, density)
    pf = os.path.join(a.work, f"prompt-{rid}-{mode}.txt")
    open(pf, "w").write(prompt)
    return budget, target, prompt, pf


def measure_mode(R, item, path, a, cell, verbs, density, rows, deferred):
    """One rung x one thinking mode: size its prompt, then measure its verbs, run first (it counts). -> density"""
    rid, tok, mode = cell
    # Each mode's prompt leaves room for THAT mode's answer budget, no more: sizing an off-mode
    # prompt by the thinking budget built it below a rung the model could hold (quorum 2, #3715).
    # At the `declared` rung (tok == context_length) the prompt is context_length - budget - 1,
    # which the judge's `prompt_tokens >= tok` refuses: that conflict is the judge's to rule on
    # (reported on #3712), not this file's to hide.
    budget, target, prompt, pf = cell_prompt(item, a, cell, density)
    measured = None
    for verb in sorted(verbs, key=lambda v: v != "run"):
        row = base_row(item, verb, mode, rid, budget)
        if (why := a.admit_obj.check(item, tok, rid, verb)):
            rows.append(defer(row, why))
            continue
        if verb == "serve":
            rows.append(row)
            deferred.append((len(rows) - 1, prompt, mode, budget, measured))
            continue
        if verb == "run":
            row, prompt, density = measure_run_sized(R, path, pf, prompt, target, density, (item, mode, rid, budget))
            measured = row["prompt_tokens"] or None
        else:
            row = (measure_chat if verb == "chat" else measure_code)(R, path, prompt, mode, budget, row)
        rows.append(borrow_count(row, measured))
    return density


def measure_deferred(R, item, path, a, rows, deferred):
    """The serve cells, on ONE serve per model, after every other cell of it (see measure_item)."""
    serve = None
    try:
        why = a.admit_obj.check_serve(item, {rows[i]["context"] for i, *_ in deferred}) if deferred else None
        for i, prompt, mode, budget, measured in deferred:
            if why:
                rows[i] = defer(rows[i], why)
                continue
            serve = serve or Serve(R, path, a.serve_ceiling)
            rows[i] = borrow_count(measure_serve(serve, prompt, mode, budget, rows[i], R.timeout), measured)
    finally:
        if serve:
            serve.close()


def measure_rung(R, item, path, a, rung, jobs, density, rows, deferred):
    """Every (mode, verb) cell owed at one rung. -> density"""
    rid, tok = rung
    if tok is None:
        rows += [{**base_row(item, verb, mode, rid, a.max_tokens), "reason": "rung has no token count"}
                 for mode, verb in jobs]
        return density
    for mode in sorted({m for m, _ in jobs}):
        density = measure_mode(R, item, path, a, (rid, tok, mode), [v for m, v in jobs if m == mode],
                               density, rows, deferred)
    return density


def measure_item(R, item, path, L, rungs_doc, a):
    rows, deferred, density = [], [], a.chars_per_token
    by_rung = {}
    for rid, tok, mode, verb in cells_for(item, L, rungs_doc):
        by_rung.setdefault((rid, tok), []).append((mode, verb))
    # The serve cells run LAST, after every run/chat/code cell of this model. `apr serve` holds the GPU lock for its
    # whole life, so a serve kept up across rungs made the next rung's locked `apr run` wait LOCK_WAIT and be refused,
    # and every cell after it (09-28 pilot, #3715). Deferring keeps ONE serve per model and never waits on ourselves.
    for (rid, tok), jobs in sorted(by_rung.items(), key=lambda kv: kv[0][1] or 0):
        density = measure_rung(R, item, path, a, (rid, tok), jobs, density, rows, deferred)
    measure_deferred(R, item, path, a, rows, deferred)
    return rows


# ------------------------------------------------------------------------------------------ main
def cmd_enrich(a):
    """inventory.jsonl + models (file|path) -> enriched inventory.jsonl (same rows, same order)."""
    paths = dict(l.rstrip("\n").split("|", 1) for l in open(a.models) if "|" in l)
    R = Runner(a.apr, None, 0, 120)  # inspect reads a header: no GPU, no lock
    rows = [json.loads(l) for l in open(a.inventory) if l.strip()]
    with open(a.out, "w") as f:
        for it in rows:
            rc, out, _ = R.call(["inspect", paths.get(it["file"], ""), "--json"])
            try:
                ins = json.loads(out) if rc == 0 else {}
            except json.JSONDecodeError:
                ins = {}
            it.update(inventory_terms(ins, it.get("bytes")))
            f.write(json.dumps(it) + "\n")
    return 0


def measure_inventory(R, a, L, rungs_doc, paths, dec):
    """Every inventory model --only selects, less the arches de-claimed on this host. -> (rows, matched)"""
    rows, matched = [], 0
    for it in (json.loads(l) for l in open(a.inventory) if l.strip()):
        if a.only and a.only not in (it["file"], "inv:" + it["file"]):
            continue
        matched += 1
        d = dec.get((a.host, it.get("arch")))
        if d:  # the judge owes nothing here (#4590); hours of cells would measure a claim the release does not make
            print(f"cells: {it['file']} DECLAIMED on {a.host} (arch {d['arch']}, #{d['issue']}) -- not measured", file=sys.stderr)
            continue
        rows += measure_item(R, it, paths[it["file"]], L, rungs_doc, a)
    return rows, matched


def tally(rows):
    n = lambda v: sum(r["verdict"] == v for r in rows)
    nm = f", {n('not_measured')} not_measured (admission)" if n("not_measured") else ""
    return f"cells: {len(rows)} row(s), {n('pass')} pass, {n('refused')} refused{nm}"


def cmd_measure(a):
    import yaml
    L = yaml.safe_load(open(a.ladder))["ladder"]
    rungs_doc = json.load(open(a.rungs))
    paths = dict(l.rstrip("\n").split("|", 1) for l in open(a.models) if "|" in l)
    R = Runner(a.apr, a.lock, a.lock_wait, a.timeout)
    a.admit_obj = Admit(a)
    dec, drc = J.declaimed(L.get("cells") or {}, {h.get("id") for h in L.get("hosts") or []}, lambda w: print("cells: refused -- " + w, file=sys.stderr))
    if drc:
        return 1
    rows, matched = measure_inventory(R, a, L, rungs_doc, paths, dec)
    if a.only and not matched:
        # model_ladder.sh accepts a rung id for --only; cells are owed per INVENTORY model, so a rung id
        # selects none. Zero rows at rc 0 would read as "this host owes no cells" (quorum 2, #3715).
        print(f"cells: refused -- --only {a.only!r} names no inventory model; cells are measured per model", file=sys.stderr)
        return 2
    json.dump(rows, open(a.out, "w"), indent=1)
    print(tally(rows))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gpumem")
    for name in ("enrich", "measure"):
        s = sub.add_parser(name)
        s.add_argument("--apr", required=True)
        s.add_argument("--inventory", required=True)
        s.add_argument("--models", required=True, help="file|path lines, the ladder's INVENTORY")
        s.add_argument("--out", required=True)
    m = sub.choices["measure"]
    m.add_argument("--ladder", required=True)
    m.add_argument("--rungs", required=True)
    m.add_argument("--work", required=True)
    m.add_argument("--lock", default="")
    m.add_argument("--host", default="", help="this host's ladder id: a cells.declaimed arch on it is not measured")
    m.add_argument("--lock-wait", type=int, default=1800)
    m.add_argument("--timeout", type=int, default=3600, help="per apr call, seconds")
    m.add_argument("--serve-ceiling", type=int, default=600)
    m.add_argument("--max-tokens", type=int, default=64)
    m.add_argument("--max-tokens-thinking", type=int, default=1024, help="a think block must have room to CLOSE")
    m.add_argument("--chars-per-token", type=float, default=4.5)
    m.add_argument("--only", default="")
    m.add_argument("--admit", action="store_true", help="per-cell memory admission (#6211): defer a cell as not_measured when the host says no")
    m.add_argument("--admit-headroom-gib", type=int, default=8, help="free memory left after the cell's own need")
    m.add_argument("--admit-swap-pct", type=int, default=25, help="max swap in use")
    m.add_argument("--admit-runner-jobs", type=int, default=0, help="max live runner jobs other than our own ancestors")
    m.add_argument("--admit-probe-file", default="", help="a JSON host reading to use instead of /proc (the case table's)")
    a = p.parse_args(argv)
    if a.cmd == "gpumem":
        t, f = gpu_memory()
        print(json.dumps({"gpu_mem_total_bytes": t, "gpu_mem_free_bytes": f}))
        return 0
    return cmd_enrich(a) if a.cmd == "enrich" else cmd_measure(a)


if __name__ == "__main__":
    sys.exit(main())
