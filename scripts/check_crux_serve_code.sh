#!/usr/bin/env bash
# guard-tree: serial
# (guard_tree.sh runs this guard after the pool, alone: its serve rows time real child processes; it failed only inside the 8-way pool (#4046))
# check_crux_serve_code.sh: the case table for the CRUX serve and code producers (#3962):
# scripts/lib/crux_serve_routes.py (every route apr serve mounts, both modes) and
# scripts/lib/crux_apr_code.py (`apr code -p`). Hermetic: the server is
# scripts/lib/crux_fake_serve.py and `apr` is a fake script, so it needs no model and
# no GPU.
#
# WHY A TABLE. A stream judged on its status alone passed half the serve routes
# (#3957 F4c). A route derived through a hand-written filter left /api/chat unprobed
# (#3715). Each row below plants one of those failures and requires the RED it names.
# A row that passes on the correct code proves nothing by itself, so each must-RED row
# is also run against a MUTANT of the code that deletes the check it relies on, and
# the row must FAIL there (a mutant must be killed). A case the mutant survives is a
# case that cannot go RED.
#
# Exit: 0 every row behaved and every mutant was killed · 1 a row or mutant broke · 2 ENV.
set -uo pipefail
# guard_tree.sh probes `--help` to decide whether to run a self-test. Answer it before any work:
# a probe that fell through to the body ran this whole guard a second time, serially (#4046).
case "${1:-}" in -h|--help) printf 'usage: bash scripts/check_crux_serve_code.sh (no arguments: runs its rows and mutants)\n'; exit 0 ;; esac

ROOT=$(cd "$(dirname "$0")/.." && pwd) || exit 2
PROG=check_crux_serve_code
for tool in python3 flock; do
  command -v "$tool" > /dev/null 2>&1 || { printf '%s: ENV - %s is missing\n' "$PROG" "$tool" >&2; exit 2; }
done
ROUTES_PY="$ROOT/scripts/lib/crux_serve_routes.py"
CODE_PY="$ROOT/scripts/lib/crux_apr_code.py"
FAKE="$ROOT/scripts/lib/crux_fake_serve.py"
for f in "$ROUTES_PY" "$CODE_PY" "$FAKE"; do
  [ -f "$f" ] || { printf '%s: ENV - %s not found\n' "$PROG" "$f" >&2; exit 2; }
done

TMP=$(mktemp -d) || exit 2
SRV=""
_cleanup() {
  # Only the guard's own shell cleans up (#5012). A child forked for `cmd &` keeps this trap
  # until it execs, and bash runs the EXIT trap when a TERM kills it. T3 TERMs its server the
  # moment the pid is written; on a loaded merge queue that TERM landed before the exec, so
  # _cleanup ran IN THE CHILD and removed $TMP under T3 and T4. In a forked child $$ is still
  # the guard's pid and BASHPID is the child's own. A bash without BASHPID (3.2) falls back to
  # cleaning up everywhere, as before.
  [ "${BASHPID:-$$}" = "$$" ] || return 0
  [ -n "$SRV" ] && kill "$SRV" 2> /dev/null
  # A stubborn() server that a row left running dies with the guard, however the guard ends (#5019).
  if declare -F stub_reap > /dev/null; then
    for f in ${STUBS:-}; do stub_reap "$f"; done
  fi
  case "${TMP:-}" in
    /tmp/?*|/var/folders/?*|"${TMPDIR:-/tmp}"/?*) rm -rf -- "$TMP" || : ;;
    *) : ;;
  esac
}
trap _cleanup EXIT
# guard_server <pid>: kill that server when this harness dies by ANY signal, SIGKILL included (a runner
# cancelling a job kills the tree with KILL, which no trap sees; the servers then lived 2-3 days at ppid 1).
# The watcher is its own process, off the harness's fds so it never holds a CI step's output pipe open.
guard_server() {
  local srv="$1" par=$$
  # the id is read after the fork has exec'd, so a recycled pid (another cmdline) is left alone
  ( trap - EXIT INT TERM; sleep 1; id=$(tr "\0" " " < "/proc/$srv/cmdline" 2> /dev/null); while kill -0 "$par" 2> /dev/null && [ "$(tr "\0" " " < "/proc/$srv/cmdline" 2> /dev/null)" = "$id" ]; do sleep 2; done
    [ "$(tr "\0" " " < "/proc/$srv/cmdline" 2> /dev/null)" = "$id" ] && kill "$srv" 2> /dev/null ) < /dev/null > /dev/null 2>&1 &
}

FAILS=0
ROWS=0
ok() { ROWS=$((ROWS + 1)); printf '  ok   %s\n' "$1"; }
bad() { ROWS=$((ROWS + 1)); FAILS=$((FAILS + 1)); printf '  FAIL %s\n' "$1"; }

free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
start() { # start <index> <fault> [extra fake-serve args...]: (re)start the fixture server; sets URL
  [ -n "$SRV" ] && { kill "$SRV" 2> /dev/null; wait "$SRV" 2> /dev/null; }
  local port i idx="$1" flt="$2"
  shift 2
  port=$(free_port)
  python3 "$FAKE" --port "$port" --index "$idx" --fault "$flt" "$@" > /dev/null 2>&1 &
  SRV=$!; guard_server "$SRV"
  URL="http://127.0.0.1:$port"
  for i in $(seq 1 300); do curl -sf "$URL/health" > /dev/null 2>&1 && return 0; sleep 0.1; done
  printf '%s: ENV - fixture server did not come up\n' "$PROG" >&2
  exit 2
}

# The prompts: one single-turn, one two-turn (the state_recall shape).
printf '%s' '{"id":"p1","messages":[{"role":"user","content":"What is 2+2? Answer in <answer></answer>."}]}' > "$TMP/prompt-p1.json"
printf '%s' '{"id":"p2","messages":[{"role":"user","content":"Remember 4."},{"role":"user","content":"What did I ask you to remember?"}]}' > "$TMP/prompt-p2.json"
printf '64' > "$TMP/maxtok-p1.txt"
printf '64' > "$TMP/maxtok-p2.txt"

# field <json file> <python expr on d>: print a value from a driver's output JSON
field() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2" 2> /dev/null; }

# drive_case <label> <py> <route> <mode> <prompt> <want rc> <fault prefix|-> [extra drive args...]
drive_case() {
  local label="$1" py="$2" route="$3" mode="$4" pid="$5" want="$6" fp="$7" rc got
  shift 7
  python3 "$py" drive --url "$URL" --route "$route" --mode "$mode" --prompt-file "$TMP/prompt-$pid.json" \
    --max-tokens 64 --out "$TMP/out.json" --timeout 20 "$@" > /dev/null 2>&1
  rc=$?
  got=$(field "$TMP/out.json" 'd.get("protocol_fault") or ""')
  if [ "$rc" != "$want" ]; then CASE_WHY="rc $rc, wanted $want (fault: ${got:-none})"; return 1; fi
  if [ "$fp" != - ]; then
    case "$got" in "$fp"*) ;; *) CASE_WHY="fault '$got', wanted '$fp...'"; return 1 ;; esac
    [ "$(field "$TMP/out.json" 'd.get("text")')" = None ] || { CASE_WHY="a faulted cell carried text"; return 1; }
  fi
  return 0
}
row() { # row <label> drive_case-args...
  local label="$1"
  shift
  CASE_WHY=""
  if drive_case "$label" "$@"; then ok "$label"; else bad "$label: $CASE_WHY"; fi
}

printf -- '--- %s: serve routes (drive) ---\n' "$PROG"
start normal ok
row "S1 chat non-stream answers" "$ROUTES_PY" "POST /v1/chat/completions" nonstream p1 0 -
row "S2 chat stream answers ([DONE] + finish_reason)" "$ROUTES_PY" "POST /v1/chat/completions" stream p1 0 -
row "S3 /generate with no renderer is REFUSED, never sent unrendered text" "$ROUTES_PY" "POST /generate" nonstream p1 4 -
row "S4 /generate rendered answers" "$ROUTES_PY" "POST /generate" nonstream p1 0 - --render-url "$URL"
if [ "$(field "$TMP/out.json" 'len(d["reported"]["rendered_prompts"])')" = 1 ]; then ok "S4b the rendered prompt's sha256 is recorded"
else bad "S4b the rendered prompt's sha256 is recorded"; fi
row "S5 /stream/generate (event: done) answers" "$ROUTES_PY" "POST /stream/generate" stream p1 0 - --render-url "$URL"
row "S6 /api/chat NDJSON stream answers" "$ROUTES_PY" "POST /api/chat" stream p1 0 -
row "S7 two-turn prompt answers turn by turn" "$ROUTES_PY" "POST /api/chat" nonstream p2 0 -
if [ "$(field "$TMP/out.json" 'len(d.get("turns") or [])')" = 2 ]; then ok "S7b both turns recorded"; else bad "S7b both turns recorded"; fi
row "S7c MUST-RED a multi-turn prompt on /api/generate is REFUSED, never asked as its last turn" "$ROUTES_PY" "POST /api/generate" nonstream p2 4 -
row "S7d a one-turn prompt on /api/generate is still asked" "$ROUTES_PY" "POST /api/generate" nonstream p1 0 -
row "S8 a mode the wire lacks is REFUSED" "$ROUTES_PY" "POST /generate" stream p1 4 - --render-url "$URL"
start normal no_done
row "S9  MUST-RED OpenAI SSE with no [DONE]" "$ROUTES_PY" "POST /v1/chat/completions" stream p1 3 stream_truncated
row "S10 MUST-RED realizar SSE with no event: done" "$ROUTES_PY" "POST /stream/generate" stream p1 3 stream_truncated --render-url "$URL"
row "S11 MUST-RED NDJSON with no done:true" "$ROUTES_PY" "POST /api/chat" stream p1 3 stream_truncated
start normal zero_deltas
row "S12 MUST-RED a stream with zero content deltas" "$ROUTES_PY" "POST /v1/chat/completions" stream p1 3 stream_zero_deltas
start normal no_finish
row "S13 MUST-RED OpenAI SSE with no finish_reason" "$ROUTES_PY" "POST /v1/chat/completions" stream p1 3 stream_no_finish
start normal empty_text
row "S14 MUST-RED 200 with empty text" "$ROUTES_PY" "POST /v1/chat/completions" nonstream p1 3 empty_text
start normal http_500
row "S15 MUST-RED HTTP 500" "$ROUTES_PY" "POST /v1/chat/completions" nonstream p1 3 http_500
start normal bad_json
row "S16 MUST-RED an unparseable body" "$ROUTES_PY" "POST /v1/chat/completions" nonstream p1 3 unparseable
start normal ok
row "S17 /v1/responses non-stream answers" "$ROUTES_PY" "POST /v1/responses" nonstream p1 0 -
row "S18 /v1/responses stream answers (response.completed)" "$ROUTES_PY" "POST /v1/responses" stream p1 0 -
row "S20 /v1/messages non-stream answers" "$ROUTES_PY" "POST /v1/messages" nonstream p1 0 -
row "S21 /v1/messages stream answers (message_stop)" "$ROUTES_PY" "POST /v1/messages" stream p1 0 -
printf '%s' '{"id":"p3","messages":[{"role":"system","content":"Be terse."},{"role":"user","content":"Remember 4."},{"role":"user","content":"What?"}]}' > "$TMP/prompt-p3.json"
row "S22 /v1/messages two-turn + system prompt answers" "$ROUTES_PY" "POST /v1/messages" nonstream p3 0 -
start normal no_done
row "S19 MUST-RED /v1/responses stream with no response.completed" "$ROUTES_PY" "POST /v1/responses" stream p1 3 stream_truncated
row "S23 MUST-RED /v1/messages stream with no message_stop" "$ROUTES_PY" "POST /v1/messages" stream p1 3 stream_truncated
start normal ok --reject-completions-seed
row "S24 MUST-RED /v1/completions with seed gives HTTP 400 naming seed" "$ROUTES_PY" "POST /v1/completions" nonstream p1 3 http_400 --render-url "$URL"
if [ "$(field "$TMP/out.json" '"seed" in (d.get("protocol_fault") or "")')" = True ]; then ok "S24b HTTP 400 names seed"
else bad "S24b HTTP 400 names seed"; fi
row "S25 /v1/completions --no-completions-seed at temp 0 answers" "$ROUTES_PY" "POST /v1/completions" nonstream p1 0 - --render-url "$URL" --no-completions-seed --temperature 0
if [ "$(field "$TMP/out.json" 'd["reported"].get("seed_control")')" = "seed not sent, greedy" ]; then ok "S25b receipt records seed not sent, greedy"
else bad "S25b receipt records seed not sent, greedy"; fi
row "S26 MUST-RED /v1/completions --no-completions-seed at temp 0.7 is REFUSED" "$ROUTES_PY" "POST /v1/completions" nonstream p1 4 - --render-url "$URL" --no-completions-seed --temperature 0.7
s27_case() { # <routes py>: /v1/responses and /v1/messages stamp sampling_control (and other routes do not)
  start normal ok
  drive_case x "$1" "POST /v1/responses" nonstream p1 0 - || return 1
  [ "$(field "$TMP/out.json" 'd["reported"].get("sampling_control")')" = "temperature and seed not sent: the route refuses them, apr uses its defaults" ] || return 1
  drive_case x "$1" "POST /v1/messages" nonstream p1 0 - || return 1
  [ "$(field "$TMP/out.json" 'd["reported"].get("sampling_control")')" = "temperature and seed not sent: the route refuses them, apr uses its defaults" ] || return 1
  drive_case x "$1" "POST /v1/chat/completions" nonstream p1 0 - || return 1
  [ "$(field "$TMP/out.json" 'd["reported"].get("sampling_control")')" = None ]
}
if s27_case "$ROUTES_PY"; then ok "S27 /v1/responses and /v1/messages receipts record sampling_control"
else bad "S27 /v1/responses and /v1/messages receipts record sampling_control"; fi

printf -- '--- %s: the route universe (plan / sweep / rows) ---\n' "$PROG"
printf '%s\n' '["p1", ["serve run", "serve stream"]]' > "$TMP/list.jsonl"
plan_case() { # <label> <index> <want rc> <python assertion on the plan>
  start "$2" ok
  python3 "$ROUTES_PY" plan --url "$URL" > "$TMP/plan.json" 2> /dev/null
  local rc=$?
  if [ "$rc" = "$3" ] && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert eval(sys.argv[2])' "$TMP/plan.json" "$4" 2> /dev/null
  then ok "$1"; else bad "$1 (rc $rc: $(head -c 200 "$TMP/plan.json"))"; fi
}
plan_case "P1 the fixture's index classifies fully" normal 0 'not d["unclassified"] and len(d["generation"]) == 9'
plan_case "P2 MUST-RED a route no table knows is unclassified" extra 1 'd["unclassified"] == ["POST /v1/brand-new"]'
plan_case "P3 MUST-RED a router with no index" none 1 'd["no_route_index"]'
# #3962 B4: every generation route has an ORACLE route (the comparator route that asks its question in
# the same representation), and the oracle's wire carries every mode the apr route is driven in.
oracle_assert() { # <routes.py> <python assertion; R is that file loaded as a module>: rc 0 iff it holds
  python3 -c 'import importlib.util,subprocess,sys
spec = importlib.util.spec_from_file_location("R", sys.argv[1]); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
assert eval(sys.argv[2])' "$1" "$2" 2> /dev/null
}
O1='all(R.oracle_route(r) in R.GENERATION and set(g["modes"]) <= set(R.GENERATION[R.oracle_route(r)]["modes"]) for r, g in R.GENERATION.items())'
O2='subprocess.run([sys.executable, sys.argv[1], "oracle-routes"], capture_output=True, text=True).stdout.strip().split(",") == sorted(set(R.ORACLE_ROUTE_BY_KIND.values()))'
O3='R.GENERATION.update({"POST /v1/brand-new": {"kind": "brand_new", "modes": ("nonstream",)}}) or R.oracle_route("POST /v1/brand-new") is None'
if oracle_assert "$ROUTES_PY" "$O1"; then ok "O1 every generation route maps to an oracle route whose wire has its modes"; else bad "O1 oracle map"; fi
if oracle_assert "$ROUTES_PY" "$O2"; then ok "O2 oracle-routes prints exactly the mapped set"; else bad "O2 oracle-routes"; fi
if oracle_assert "$ROUTES_PY" "$O3"; then ok "O3 MUST-RED a route of an unmapped kind has no oracle"; else bad "O3 unmapped kind"; fi
RUST_ROUTES="$ROOT/tools/aprender-crux-judge/src/serve_routes.rs"
parity_check() { # <routes.py> <serve_routes.rs>: 0 iff GENERATION & ORACLE_ROUTE_BY_KIND match
  python3 - "$1" "$2" <<'PY' 2> /dev/null
import importlib.util, re, sys
spec = importlib.util.spec_from_file_location("R", sys.argv[1]); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
src = open(sys.argv[2]).read()
def parse_const(name):
    m = re.search(r'const\s+' + name + r'\s*:[^=]+=\s*&\[(.*?)\];', src, re.S)
    assert m, f"missing {name}"
    body = re.sub(r'/\*.*?\*/', '', m.group(1), flags=re.S)
    body = re.sub(r'//[^\n]*', '', body)
    pairs = re.findall(r'\("([^"]+)",\s*"([^"]+)"\)', body)
    assert len(pairs) == len(dict(pairs)), f"duplicate key in {name}"
    return dict(pairs)
assert parse_const("GENERATION") == {r: g["kind"] for r, g in R.GENERATION.items()}
assert parse_const("ORACLE_ROUTE_BY_KIND") == dict(R.ORACLE_ROUTE_BY_KIND)
PY
}
if parity_check "$ROUTES_PY" "$RUST_ROUTES"; then ok "O4 Python and Rust serve_routes tables match 100%"; else bad "O4 Python/Rust serve_routes parity"; fi
# A mounted route that returns ids and no text is classified, so the nightly sweep does not emit a RED
# unclassified_route cell for it (models-crux went red on POST /v1/chat/prompt-ids after abf66f9086).
P4='"POST /v1/chat/prompt-ids" in R.NOT_GENERATION and "POST /v1/chat/prompt-ids" not in R.GENERATION'
if oracle_assert "$ROUTES_PY" "$P4"; then ok "P4 POST /v1/chat/prompt-ids is classified not-generation"; else bad "P4 prompt-ids classification"; fi

sweep_rows() { # <index> <out dir> [cell-why]: sweep + rows into $TMP/<dir>/manifest.jsonl
  start "$1" ok
  mkdir -p "$TMP/$2"
  : > "$TMP/$2/manifest.jsonl"
  [ "${3:-}" = skip ] || python3 "$ROUTES_PY" sweep --url "$URL" --prompt-list "$TMP/list.jsonl" --prompt-dir "$TMP" \
    --out-dir "$TMP/$2" --render-url "$URL" --timeout 20 > /dev/null 2>&1
  python3 "$ROUTES_PY" rows --out-dir "$TMP/$2" --prompt-list "$TMP/list.jsonl" --manifest "$TMP/$2/manifest.jsonl" \
    --engine apr --sha abc --host h --backend gpu --cell-why "${4:-}" > /dev/null 2>&1
}
manifest_assert() { # <label> <dir> <python assertion over `gen` (gen rows) and `ext` (other rows)>
  if python3 - "$TMP/$2/manifest.jsonl" "$3" <<'PY' 2> /dev/null
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
gen = [r for r in rows if r["kind"] == "gen"]
ext = [r for r in rows if r["kind"] != "gen"]
def out(r):
    return json.load(open(r["stdout"])) if r.get("stdout") else {}
assert eval(sys.argv[2])
PY
  then ok "$1"; else bad "$1"; fi
}
sweep_rows normal ok
manifest_assert "R1 every generation route x mode is a row, all answered" ok \
  'len(gen) == 15 and all(r["rc"] == 0 and out(r)["text"] for r in gen) and {r["verb"] for r in gen} == {"serve run", "serve stream"}'
manifest_assert "R1b the route universe is recorded" ok 'ext and ext[0]["kind"] == "serve_routes" and not ext[0]["unclassified"]'
# aprender-83 (freeze sweep): a multi-turn prompt is never driven on a single-prompt wire, and the
# plan says so -- a skipped pair is recorded, never silently absent.
cp "$TMP/list.jsonl" "$TMP/list.bak"; printf '%s\n' '["p2", ["serve run", "serve stream"]]' > "$TMP/list.jsonl"
sweep_rows normal multiturn
if python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))
na = {(x["route"], x["prompt_id"]) for x in p["not_applicable"]}
assert ("POST /api/generate", "p2") in na and not any(c["route"] == "POST /api/generate" for c in p["cells"])
assert any(c["route"] == "POST /api/chat" and c["prompt_id"] == "p2" for c in p["cells"])' "$TMP/multiturn/plan.json" 2> /dev/null
then ok "W5 a multi-turn prompt skips /api/generate in the plan (recorded) and is still driven on /api/chat"
else bad "W5 multi-turn plan: $(head -c 300 "$TMP/multiturn/plan.json" 2> /dev/null)"; fi
mv "$TMP/list.bak" "$TMP/list.jsonl"
sweep_rows extra extra
manifest_assert "R2 MUST-RED an unclassified route is a RED row per verb, text null" extra \
  'sorted(r["verb"] for r in gen if r["route"] == "POST /v1/brand-new") == ["serve run", "serve stream"] and all(r["rc"] == 3 and out(r)["protocol_fault"].startswith("unclassified_route") and out(r)["text"] is None for r in gen if r["route"] == "POST /v1/brand-new")'
sweep_rows none none
manifest_assert "R3 MUST-RED no route index is a RED row per verb" none \
  'len(gen) == 2 and all(r["route"] == "GET /" and r["rc"] == 3 and out(r)["protocol_fault"].startswith("no_route_index") for r in gen)'
sweep_rows normal nosweep skip "the GPU lock was not had"
manifest_assert "R4 MUST-RED a sweep that never ran is a refused row per verb, never a gap" nosweep \
  'len(gen) == 2 and all(r["refused"] == "the GPU lock was not had" and r["rc"] is None for r in gen)'
# #4341: a sweep its timeout kills keeps every cell it finished; only the cells never driven are
# refused, each naming the kill. Before, plan.json was written at the end, so a killed sweep lost all.
killed_sweep() { # <routes py>: sweep the 1 s-late server under `timeout 9` (15 cells, over 15 s), then rows; the assertion is the status
  rm -rf "$TMP/killed"; mkdir -p "$TMP/killed"
  timeout 9 python3 "$1" sweep --url "$SLOW_URL" --prompt-list "$TMP/list.jsonl" --prompt-dir "$TMP" \
    --out-dir "$TMP/killed" --render-url "$SLOW_URL" --timeout 20 > /dev/null 2>&1
  python3 "$1" rows --out-dir "$TMP/killed" --prompt-list "$TMP/list.jsonl" --manifest "$TMP/killed/manifest.jsonl" \
    --engine apr --sha abc --host h --backend gpu > /dev/null 2>&1
  python3 -c 'import json,sys
g = [r for r in (json.loads(l) for l in open(sys.argv[1]) if l.strip()) if r["kind"] == "gen"]
done = [r for r in g if r["rc"] == 0 and json.load(open(r["stdout"]))["text"]]
left = [r for r in g if r["rc"] is None and "killed before this cell ran" in (r["refused"] or "")]
assert len(g) == 15 and done and left and len(done) + len(left) == 15' "$TMP/killed/manifest.jsonl" 2> /dev/null
}
r5_row() {
  if killed_sweep "$ROUTES_PY"; then ok "R5 a killed sweep keeps its finished cells; the rest are refused rows naming the kill"
  else bad "R5 killed sweep: $(head -c 300 "$TMP/killed/manifest.jsonl" 2> /dev/null)"; fi
}
# SIDE BY SIDE. The rows that sleep (the teardown's 15 s and 10 s waits, the killed sweep's bound) took
# most of this guard's time and none of its CPU. Each now runs in the background in a directory of its
# own, with its own fake nvidia-smi and fake kill; what they print is shown and counted at the end.
declare -A SIDE=()
STARTED=() # the names in the order of their start: every one of them is collected
side_run() { # side_run COMMAND...: the row's own TMP and failure count, for all it calls
  local TMP="$SIDE_DIR"
  local FAILS=0
  fakes && "$@"
  [ "$FAILS" = 0 ]
}
side() { # side NAME COMMAND...: that row in the background, in the directory side/NAME
  local name="$1"
  shift
  SIDE_DIR="$TMP/side/$name"
  if ! mkdir -p "$SIDE_DIR" || ! cp "$TMP"/prompt-*.json "$TMP"/maxtok-*.txt "$TMP/list.jsonl" "$SIDE_DIR/"; then exit 2; fi
  side_run "$@" > "$SIDE_DIR/out" 2>&1 &
  SIDE["$name"]=$!
  STARTED+=("$name")
}
said() { # said NAME: what that row printed, counted here; a row that printed no verdict is a failed one
  local rc=0
  local out="$TMP/side/$1/out"
  wait "${SIDE[$1]}" || rc=$?
  cat "$out"
  grep -q '^  \(ok  \|FAIL\) ' "$out" || { printf '  FAIL %s: the row gave no verdict\n' "$1"; rc=1; }
  ROWS=$((ROWS + 1))
  if [ "$rc" != 0 ]; then FAILS=$((FAILS + 1)); fi
}
fakes() { # the fake nvidia-smi and the fake kill of $TMP, each reading and writing there
  FAKE_SMI="$TMP/fake-smi"
  printf '#!/usr/bin/env bash\ncat "%s" 2> /dev/null\n' "$TMP/smi-pids" > "$FAKE_SMI"
  FAKE_KILL="$TMP/fake-kill"
  printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" >> "%s"\n' "$TMP/kill.log" > "$FAKE_KILL"
  chmod +x "$FAKE_SMI" "$FAKE_KILL"
}
collect() { local n; for n in "${STARTED[@]}"; do said "$n"; done; } # every row that was started
# The collector's own proof: of two planted rows, one failing and one silent, both must be counted as failed.
collector_row() {
  local ROWS=0 FAILS=0
  local -a STARTED=()
  local -A SIDE=()
  side planted_failing bad "planted: a side row that fails"
  side planted_silent true
  collect
  [ "$ROWS" = 2 ] && [ "$FAILS" = 2 ]
}
if collector_row > "$TMP/collector.out"; then ok "a side row that fails is counted, and so is one without a verdict"
else bad "a side row that fails, or one without a verdict, was not counted: $(tr '\n' ' ' < "$TMP/collector.out")"; fi
# One slow server for R5, M18 and M19, so that no two of them can be handed the same port. SRV is
# emptied so that a later start() leaves it running; guard_server ends it with the guard.
start normal slow
SLOW="$SRV"
SLOW_URL="$URL"
SRV=
side r5 r5_row

# #7073: the DRIVER'S OWN serve cell against a server that 404s a model name it does not serve, as
# apr serve does. The driver's cell_add and serve_wait_line, the library under test, `true` for apr.
served_cell() { # <fake_apr mode> <cells lib>: leaves $TMP/cell/manifest.jsonl
  local port i
  [ -n "$SRV" ] && { kill "$SRV" 2> /dev/null; wait "$SRV" 2> /dev/null; }
  port=$(free_port)
  FAKE_APR_MODE="$1" python3 "$ROOT/scripts/lib/model_ladder_cells_produce_cases/fake_apr.py" serve --port "$port" > /dev/null 2>&1 &
  SRV=$!; guard_server "$SRV"
  URL="http://127.0.0.1:$port"
  for i in $(seq 1 300); do curl -sf "$URL/health" > /dev/null 2>&1 && break; sleep 0.1; done
  rm -rf "$TMP/cell"; mkdir -p "$TMP/cell"
  cp "$TMP/prompt-p1.json" "$TMP/maxtok-p1.txt" "$TMP/cell/"
  printf '%s\n' '["p1", ["serve run"]]' > "$TMP/cell/serve-prompts.jsonl"  # that fake has no stream wire
  WORK="$TMP/cell" PORT="${URL##*:}" CRUX_NVIDIA_SMI=true bash -c 'cd "$1" || exit 2
    . <(sed -n "/^cell_add() {/,/^}/p;/^serve_wait_line() {/,/^}/p" scripts/crux_inference_dogfood.sh); declare -F cell_add serve_wait_line > /dev/null || exit 3
    . "$2" || exit 2
    free_port() { printf %s "$PORT"; }; want() { return 1; }; run_cell() { CELL_WHY=""; bash "$1"; }
    rows_for() { echo 0; }
    SHA12=abc SHA=abc HOST=h BACKEND=gpu APR=true APR_BE=gpu M=m.gguf THINK=off TEMP=0 SEED=1 TMO=20
    HAVE_LLAMA=0 HAVE_OLLAMA=0 OL_REFUSED="" HF_MODEL_WHY="" MANIFEST="$WORK/manifest.jsonl"
    serve_routes_cell' served_cell "$ROOT" "$2" > /dev/null 2>&1
}
CELLS="$ROOT/scripts/lib/crux_cells_serve_code.sh"
m_n1() { local o; served_cell good "$1"; o=$(manifest_assert x cell 'any(not r["refused"] for r in gen) and all(r["rc"] == 0 and out(r)["text"] for r in gen if not r["refused"])') && [[ "$o" == *'  ok '* ]]; }
if m_n1 "$CELLS"; then ok "N1 the serve cell asks apr serve for the model it serves (#7073)"
else bad "N1 the serve cell asks apr serve for a name it does not serve: $(grep -ho 'http_404[^}]\{0,120\}' "$TMP"/cell/abc/serve/apr/*.json 2> /dev/null | head -n 1)"; fi
served_cell unnamed "$CELLS"
manifest_assert "N2 MUST-RED a server that names no model fails the cell, saying so; no default name is sent" cell \
  'gen and all("did not name the model it serves" in (r["refused"] or "") and r["rc"] is None for r in gen)'

printf -- '--- %s: the code verb (apr code -p) ---\n' "$PROG"
FAKE_APR="$TMP/fake-apr"
cat > "$FAKE_APR" <<'SH'
#!/usr/bin/env bash
if [ "${1:-} ${2:-}" = "code --help" ]; then
  [ "${FAKE_APR_FLAGS:-0}" = 1 ] && printf '      --no-gpu\n      --gpu\n      --max-tokens <MAX_TOKENS>\n      --thinking <THINKING>\n'
  exit 0
fi
[ -n "${FAKE_ARGV:-}" ] && printf '%s\n' "$@" > "$FAKE_ARGV"
case "${FAKE_APR_MODE:-ok}" in
  ok)       printf '%s\n' '{"type":"result","subtype":"success","is_error":false,"status":"ok","result":"```python\ndef add(a, b):\n    return a + b\n```","num_turns":1}' ;;
  is_error) printf '%s\n' '{"type":"result","subtype":"error","is_error":true,"status":"error","result":"boom"}' ;;
  not_json) printf 'Launched apr serve\nplain text\n' ;;
  exit1)    printf 'apr: model not found\n' >&2; exit 1 ;;
  ready_timeout) printf 'Launched apr serve on port 43210 (pid 4242)\nError: apr serve did not become ready within 120s (override via APR_SERVE_READY_TIMEOUT_S)\n' >&2; exit 1 ;;
  empty)    printf '%s\n' '{"type":"result","is_error":false,"status":"ok","result":""}' ;;
esac
SH
chmod +x "$FAKE_APR"
code_case() { # <label> <py> <mode> <prompt> <want rc> <fault prefix|-> [extra wrapper args...]
  local rc got
  FAKE_APR_MODE="$3" python3 "$2" --apr "$FAKE_APR" --model m.gguf --prompt-file "$TMP/prompt-$4.json" \
    --max-tokens 64 --out "$TMP/code.json" --timeout 20 "${@:7}" > /dev/null 2>&1
  rc=$?
  got=$(field "$TMP/code.json" 'd.get("protocol_fault") or ""')
  if [ "$rc" = "$5" ] && { [ "$6" = - ] || case "$got" in "$6"*) true ;; *) false ;; esac; }; then return 0; fi
  CASE_WHY="rc $rc (wanted $5), fault '${got:-none}'"
  return 1
}
crow() { local l="$1"; shift; CASE_WHY=""; if code_case "$l" "$@"; then ok "$l"; else bad "$l: $CASE_WHY"; fi; }
crow "C1 an ok envelope is read raw" "$CODE_PY" ok p1 0 -
if [ "$(field "$TMP/code.json" 'd["text"].startswith("```python")')" = True ]; then ok "C1b the reply is copied raw, fences kept"; else bad "C1b the reply is copied raw"; fi
crow "C2 MUST-RED is_error envelope" "$CODE_PY" is_error p1 3 is_error
crow "C3 MUST-RED stdout that is not the envelope" "$CODE_PY" not_json p1 3 not_json
crow "C4 MUST-RED a non-zero exit" "$CODE_PY" exit1 p1 3 exit_1
if [ "$(field "$TMP/code.json" '"apr: model not found" in (d["reported"].get("stderr_tail") or "")')" = True ]; then
  ok "C4b non-zero exit preserves apr stderr tail in reported.stderr_tail"
else bad "C4b stderr_tail missing on non-zero exit"; fi
crow "C5 MUST-RED an empty result" "$CODE_PY" empty p1 3 empty_text
crow "C9 MUST-RED startup readiness timeout is classified explicitly" "$CODE_PY" ready_timeout p1 3 startup_readiness_timeout
if [ "$(field "$TMP/code.json" '"did not become ready within 120s" in (d["reported"].get("stderr_tail") or "")')" = True ]; then
  ok "C9b startup readiness timeout preserves apr stderr tail in reported.stderr_tail"
else bad "C9b stderr_tail missing on startup readiness timeout"; fi
crow "C6 a multi-turn prompt is REFUSED for the code verb" "$CODE_PY" ok p2 4 -
crow "C7 MUST-RED the cpu lane is REFUSED when apr code has no backend flag" "$CODE_PY" ok p1 4 - --backend cpu
export FAKE_APR_FLAGS=1 FAKE_ARGV="$TMP/argv.txt"
crow "C8 with #3978's flags the cpu lane runs" "$CODE_PY" ok p1 0 - --backend cpu
if grep -q -- '--no-gpu --max-tokens 64 --thinking off --' <<< "$(tr '\n' ' ' < "$TMP/argv.txt")" \
  && [ "$(field "$TMP/code.json" 'd["reported"]["backend_control"]')" = "passed: --no-gpu" ]
then ok "C8b the lane's backend, max_tokens and thinking are PASSED and recorded as controlled"
else bad "C8b controls passed (argv: $(tr '\n' ' ' < "$TMP/argv.txt"))"; fi
unset FAKE_APR_FLAGS FAKE_ARGV

printf -- '--- %s: cell teardown (every server gone, from the process table AND the GPU) ---\n' "$PROG"
TD="$ROOT/scripts/lib/crux_cell_teardown.sh"
fakes
td_case() { # <label> <want rc> <want state prefix> <td script> [pid files...]
  local label="$1" want="$2" pre="$3" td="$4" rc st
  shift 4
  CRUX_NVIDIA_SMI="$FAKE_SMI" CRUX_TEARDOWN_GPU_POLLS=4 bash "$td" "$TMP/td.state" "$@" > /dev/null 2>&1
  rc=$?
  st=$(cat "$TMP/td.state" 2> /dev/null)
  [ "$rc" = "$want" ] && case "$st" in "$pre"*) true ;; *) false ;; esac
}
tdrow() { local l="$1"; shift; if td_case "$l" "$@"; then ok "$l"; else bad "$l (state: $(cat "$TMP/td.state" 2> /dev/null))"; fi; }
stubborn() { # a server that ignores SIGTERM; its pid goes to $1
  # Publish the pid only once the trap is IN: on a loaded runner a TERM sent before the child ran
  # `trap` killed it outright, and M10 (no KILL escalation) "survived" against a server that was
  # never stubborn (#4312 guard-tree).
  # It must neither pin what the guard's caller holds nor outlive the guard (#5019). Under
  # `flock <lock> bash <guard>` it inherited the lock fd, M10's teardown (TERM, never KILL) left
  # it running, and the lock stayed held after the guard exited. So its subshell closes every fd
  # above 2 before the exec, and the server quits once the shell that started it is gone, or
  # after 120 s.
  local ready="$1.ready" i=0
  rm -f "$ready"
  (
    for f in /dev/fd/*; do
      n=${f##*/}
      case "$n" in 0|1|2|*[!0-9]*) ;; *) exec {n}>&- ;; esac
    done
    READY="$ready" exec bash -c 'trap "" TERM; : > "$READY"; i=0; while kill -0 "$PPID" 2> /dev/null && [ "$i" -lt 600 ]; do sleep 0.2; i=$((i + 1)); done'
  ) < /dev/null > /dev/null 2>&1 &
  while [ ! -e "$ready" ] && [ "$i" -lt 600 ]; do
    sleep 0.05
    i=$((i + 1))
  done
  if [ ! -e "$ready" ]; then
    printf 'stubborn: server never installed its TERM trap\n' >&2
    kill -KILL "$!" 2> /dev/null
    wait "$!" 2> /dev/null
    return 1
  fi
  printf '%s\n' "$!" > "$1"
  STUBS="${STUBS:-} $1"
}
stub_reap() { # <pid file>: KILL and wait the stubborn() server or T3 sleep it names, if that pid is still one
  local p
  p=$(cat "$1" 2> /dev/null) || return 0
  case "$p" in '' | *[!0-9]*) return 0 ;; esac
  case "$(ps -o args= -p "$p" 2> /dev/null)" in
    *'trap "" TERM; : > "$READY"'* | "sleep 30") kill -KILL "$p" 2> /dev/null && wait "$p" 2> /dev/null ;;
  esac
  return 0
}
# T0 (#5012): this guard's EXIT trap cleans up in the guard's own shell and nowhere else. A child
# forked for `cmd &` keeps the trap until it execs, and a TERM that lands first runs it there
# (the T3/T4 merge-queue flake). No row may race the scheduler, so T0 neither forks nor TERMs:
# t0_case loads _cleanup from <guard> into a fresh shell whose $TMP is a scratch dir under /tmp
# (where _cleanup acts), calls it in a subshell, where $$ is still that shell's pid exactly as in
# the forked child, and needs the dir kept; then calls it in that shell and needs the dir gone.
# Exit 1: the subshell removed it. 2: the shell's own call left it. 3: <guard> has no _cleanup.
GUARD="$ROOT/scripts/check_crux_serve_code.sh"
t0_case() { # <guard file>
  local d rc
  d=$(mktemp -d /tmp/crux-t0.XXXXXX) || return 1
  TMP="$d" SRV="" bash -c '. <(sed -n "/^_cleanup() {/,/^}/p" "$1"); declare -F _cleanup > /dev/null || exit 3
    ( _cleanup ); [ -d "$TMP" ] || exit 1; _cleanup; [ ! -d "$TMP" ] || exit 2' t0 "$1" > /dev/null 2>&1
  rc=$?
  case "$d" in /tmp/crux-t0.?*) rm -rf -- "${d:?}" ;; esac
  return "$rc"
}
if t0_case "$GUARD"; then ok "T0 the guard's EXIT trap cleans up in its own shell and never in a child (#5012)"
else bad "T0 the guard's EXIT trap ran in a child, or did not clean up in its own shell (#5012)"; fi
: > "$TMP/smi-pids"
# One line: M23's anchor is the two-space-indented reap inside m_t1, and must stay the only one.
t1_row() { stubborn "$TMP/srv1.pid"; tdrow "T1 a server that ignores TERM is KILLed, then proven gone" 0 clean "$TD" "$TMP/srv1.pid" "$TMP/absent.pid"; stub_reap "$TMP/srv1.pid"; }
side t1 t1_row
# T1b (#5019): a stubborn() server neither pins its caller's lock nor outlives the case that
# started it. t1b_case loads stubborn, stub_reap, td_case and m_t1 from <guard> into a fresh shell
# that holds a lock on fd 8. A: start a server, close fd 8, and the lock must be free while the
# server lives. B: run m_t1 against <teardown>, M10's mutant (TERM, never KILL), close fd 8, and
# the server must be gone and the lock free. Each probe follows the act it checks; nothing races.
# Exit 1: a live server held the lock. 2: a server outlived m_t1, or the lock stayed held after it.
# 3: <guard> lacks one of the functions. 4: the fixture failed (no lock, or no server).
t1b_case() { # <guard file> <teardown that never KILLs>
  local d rc=0
  d=$(mktemp -d /tmp/crux-t1b.XXXXXX) || return 1
  TMP="$d" FAKE_SMI="$FAKE_SMI" bash -c 'for f in stubborn stub_reap td_case m_t1; do
      . <(sed -n "/^$f() {/,/^}/p" "$1"); declare -F "$f" > /dev/null || exit 3
    done
    hold() { exec 8> "$TMP/lock" && flock -x 8; }
    free() { flock -n -x "$TMP/lock" true; }
    { hold && stubborn "$TMP/a.pid" && p=$(cat "$TMP/a.pid"); } || exit 4
    exec 8>&-
    free || { kill -KILL "$p"; wait "$p"; exit 1; }
    kill -0 "$p" || exit 4
    stub_reap "$TMP/a.pid"
    hold || exit 4
    m_t1 "$2"
    exec 8>&-
    p=$(cat "$TMP/srv1.pid") || exit 4
    if kill -0 "$p"; then kill -KILL "$p"; wait "$p"; exit 2; fi
    free || exit 2' t1b "$1" "$2" > /dev/null 2>&1 || rc=$?
  case "$d" in /tmp/crux-t1b.?*) rm -rf -- "${d:?}" ;; esac
  return "$rc"
}
# TD_NOKILL is M10's mutant with its two wait loops cut to one poll. A server that ignores TERM
# outlives any number of polls, so it meets the same fate, and T1b, M22 and M23 take about a second
# each instead of 25 (this guard runs serially).
M10_ANCHOR='    sig -KILL $left 2> /dev/null'
TD_NOKILL="$TMP/td-nokill.sh"
if awk -v a="$M10_ANCHOR" '$0 == a {print "    :"; n++; next}
    /^ *for _ in \$\(seq 1 [0-9]+\); do$/ {sub(/seq 1 [0-9]+/, "seq 1 1")}
    {print} END {exit n != 1}' "$TD" > "$TD_NOKILL"; then
  T1B_RC=0
  t1b_case "$GUARD" "$TD_NOKILL" || T1B_RC=$?
  if [ "$T1B_RC" = 0 ]; then ok "T1b a stubborn server holds none of its caller's fds and does not outlive M10's teardown (#5019)"
  else bad "T1b a stubborn server held its caller's lock or outlived M10's teardown (#5019; exit $T1B_RC)"; fi
else bad "T1b M10's anchor is gone from the teardown (re-anchor M10_ANCHOR: T1b runs M10's mutant)"; fi
# T2 used to write `1` here: init as the server that survives TERM and KILL. On a dev box
# that is EPERM; in a CI runner's container pid 1 IS the runner, and the row's
# `kill -TERM 1` / `kill -KILL 1` shut the runner down mid guard-tree (#4120). A survivor
# is now OUR OWN sleep behind a no-op kill (CRUX_TEARDOWN_KILL), so no row of this table
# can signal a pid it did not start.
t2_row() {
  sleep 60 > /dev/null 2>&1 &
  printf '%s\n' "$!" > "$TMP/srv2.pid"
  CRUX_TEARDOWN_KILL="$FAKE_KILL" tdrow "T2 MUST-RED a server that survives TERM and KILL fails the cell" 1 "FAILED: server" "$TD" "$TMP/srv2.pid"
  kill "$(cat "$TMP/srv2.pid")" 2> /dev/null
}
side t2 t2_row
# T2b (#4120) MUST-RED: a pid file naming 1 is REFUSED -- the cell fails and no signal is
# ever addressed to pid 1. The kill seam records every signal the teardown sends, so the
# row can prove the negative on any host, including a runner where `kill 1` would land.
m_t2b() { # <teardown script>
  printf '1\n' > "$TMP/init.pid"
  : > "$TMP/kill.log"
  CRUX_TEARDOWN_KILL="$FAKE_KILL" td_case x 1 "FAILED: pid file" "$1" "$TMP/init.pid" \
    && ! grep -qE '(^| )1( |$)' "$TMP/kill.log"
}
if m_t2b "$TD"; then ok "T2b MUST-RED a pid file naming pid 1 (init; the runner in CI) is refused and never signalled"
else bad "T2b MUST-RED a pid file naming pid 1 is refused and never signalled (state: $(cat "$TMP/td.state" 2> /dev/null); signals: $(tr '\n' ';' < "$TMP/kill.log"))"; fi
sleep 30 > /dev/null 2>&1 &
printf '%s\n' "$!" > "$TMP/srv3.pid"
STUBS="${STUBS:-} $TMP/srv3.pid"
printf '%s\n' "$(cat "$TMP/srv3.pid")" > "$TMP/smi-pids"
tdrow "T3 MUST-RED a pid still in nvidia-smi compute-apps fails the cell" 1 "FAILED: pid" "$TD" "$TMP/srv3.pid"
stub_reap "$TMP/srv3.pid"
: > "$TMP/smi-pids"
mkdir -p "$TMP/tdrows"
: > "$TMP/tdrows/manifest.jsonl"
python3 "$ROUTES_PY" rows --out-dir "$TMP/ok" --prompt-list "$TMP/list.jsonl" --manifest "$TMP/tdrows/manifest.jsonl" \
  --engine apr --sha abc --host h --backend gpu --cell-fault "cell teardown FAILED: server pid(s) 42 survived" > /dev/null 2>&1
manifest_assert "T4 MUST-RED a failed teardown makes EVERY row of the cell RED" tdrows \
  'len(gen) == 15 and all(r["refused"].startswith("cell teardown FAILED") and r["rc"] is None for r in gen)'

printf -- '--- %s: chat pty reply extraction (#3962 B3) ---\n' "$PROG"
PTY_PY="$ROOT/scripts/lib/crux_pty_chat.py"
pty_case() { # <py> <python assertion over P (the module)>: 0 when the assertion holds
  python3 - "$1" "$2" <<'PY' > /dev/null 2>&1
import importlib.util, sys
spec = importlib.util.spec_from_file_location("p", sys.argv[1]); P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
T = "What is 2+2? Reply with the final answer inside <answer></answer>."
SPIN = "What is 2+2? Reply with the final answer inside <answer></\x08/\x08/answer>.\n<answer>4</answer>"
assert eval(sys.argv[2])
PY
}
prow() { if pty_case "$PTY_PY" "$2"; then ok "$1"; else bad "$1"; fi; }
PX1='P.extract_reply(P.clean(SPIN), T) == ("<answer>4</answer>", None)'
PX2='P.extract_reply("Loading...\n<answer>4</answer>", T)[0] is None and "echo" in P.extract_reply("Loading...\n<answer>4</answer>", T)[1]'
prow "X1 a spinner-corrupted echo (the llama.cpp v2 shape) is stripped; the reply is the answer" "$PX1"
prow "X2 MUST-RED an echo that cannot be found is an ERROR, never the whole transcript as the reply" "$PX2"
prow "X3 --answer-after cuts at its LAST match" 'P.extract_reply(">>> a\n... b\nREPLY", "a\nb", r"^[.][.][.].*$") == ("REPLY", None)'
prow "X4 --answer-after with no match falls back to the echo" 'P.extract_reply("hi there\nREPLY", "hi there", r"^[.][.][.].*$") == ("REPLY", None)'

# ---- mutants: each must-RED row must FAIL against code with its check deleted --------
printf -- '--- %s: mutants (each must be KILLED by its row) ---\n' "$PROG"
mutant() { # <label> <file> <python-literal old> <python-literal new> <case command...>
  local label="$1" src="$2" old="$3" new="$4" m
  shift 4
  m="$TMP/mutant-$(basename "$src")"
  if ! python3 - "$src" "$m" "$old" "$new" <<'PY'
import sys
s = open(sys.argv[1]).read()
if s.count(sys.argv[3]) != 1:
    sys.exit("mutation anchor matched %d times" % s.count(sys.argv[3]))
open(sys.argv[2], "w").write(s.replace(sys.argv[3], sys.argv[4]))
PY
  then bad "$label: the mutation anchor is gone (re-anchor it; a mutant that cannot be planted proves nothing)"; return; fi
  CASE_WHY=""
  if "$@" "$m"; then bad "$label: SURVIVED (its row passed against the mutant)"; else ok "$label: killed"; fi
}
m_plan() { # <assertion> <py>
  python3 "$2" plan --url "$URL" > "$TMP/plan.json" 2> /dev/null
  local rc=$?
  [ "$rc" = 1 ] && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert eval(sys.argv[2])' "$TMP/plan.json" "$1" 2> /dev/null
}
# Each m_* re-runs one must-RED row with the MUTANT file as its $1 (appended by `mutant`).
m_s9() { start normal no_done; drive_case x "$1" "POST /v1/chat/completions" stream p1 3 stream_truncated; }
m_s12() { start normal zero_deltas; drive_case x "$1" "POST /v1/chat/completions" stream p1 3 stream_zero_deltas; }
m_s13() { start normal no_finish; drive_case x "$1" "POST /v1/chat/completions" stream p1 3 stream_no_finish; }
m_s14() { start normal empty_text; drive_case x "$1" "POST /v1/chat/completions" nonstream p1 3 empty_text; }
m_s3() { start normal ok; drive_case x "$1" "POST /generate" nonstream p1 4 -; }
m_p2() { start extra ok; m_plan 'd["unclassified"] == ["POST /v1/brand-new"]' "$1"; }
m_c2() { code_case x "$1" is_error p1 3 is_error; }
m_c5() { code_case x "$1" empty p1 3 empty_text; }
mutant "M1 S9 vs no terminal-event check" "$ROUTES_PY" 'if meta["terminal"] is None:' 'if False:' m_s9
mutant "M2 S12 vs no zero-delta check" "$ROUTES_PY" '    if not text:
        raise Fault("stream_zero_deltas' '    if False:
        raise Fault("stream_zero_deltas' m_s12
mutant "M3 S13 vs no finish_reason check" "$ROUTES_PY" 'if meta["finish_reason"] is None:' 'if False:' m_s13
mutant "M4 S14 vs no empty-text check" "$ROUTES_PY" '    if not text:
        raise Fault("empty_text' '    if False:
        raise Fault("empty_text' m_s14
mutant "M5 S3 vs raw routes sent unrendered" "$ROUTES_PY" 'if raw and not a.render_url:' 'if False:' m_s3
mutant "M6 P2 vs unknown routes filed as not-generation" "$ROUTES_PY" '        else:
            unclassified.append(r)' '        else:
            other.append({"route": r, "why": "?"})' m_p2
mutant "M7 C2 vs no is_error check" "$CODE_PY" 'if env.get("is_error") or env.get("status") not in (None, "ok"):' 'if False:' m_c2
mutant "M8 C5 vs no empty-result check" "$CODE_PY" 'if not env.get("result"):' 'if False:' m_c5
m_c7() { code_case x "$1" ok p1 4 - --backend cpu; }
mutant "M9 C7 vs the cpu lane run on an apr code that cannot honour it" "$CODE_PY" '    if a.backend == "cpu" and not ctl:' '    if False:' m_c7
# M17 sits above m_t1: bashrs 7.4.1 reads the quoted `continue` in its anchor as SC2242 when it
# follows the multi-line m_t1 (#5019).
side m17 mutant "M17 T2b vs pid 1 not refused" "$TD" '    case "$p" in 1) refused="$refused$f "; continue ;; esac' '' m_t2b
m_t1() { # <teardown>: T1's case. The server is reaped whatever the teardown did (#5019)
  local rc=0
  stubborn "$TMP/srv1.pid" || return 0 # no server, no case: the mutant must not count as killed
  td_case x 0 clean "$1" "$TMP/srv1.pid" || rc=1
  stub_reap "$TMP/srv1.pid"
  return "$rc"
}
side m10 mutant "M10 T1 vs no KILL escalation" "$TD" "$M10_ANCHOR" '    :' m_t1
m_t3() { STUBS="${STUBS:-} $TMP/srv3.pid"; sleep 30 > /dev/null 2>&1 & printf '%s\n' "$!" > "$TMP/srv3.pid"; cp "$TMP/srv3.pid" "$TMP/smi-pids"; local rc=0; td_case x 1 "FAILED: pid" "$1" "$TMP/srv3.pid" || rc=1; stub_reap "$TMP/srv3.pid"; return "$rc"; }
mutant "M11 T3 vs no nvidia-smi check" "$TD" 'if [ "${#pids[@]}" -gt 0 ] && command -v "$SMI" > /dev/null 2>&1; then' 'if false; then' m_t3
# M20 plants T0's bug in a copy of THIS guard: _cleanup without its main-shell check. The anchor
# is assembled from T0_ANCHOR so that this line does not match it too (the planter refuses an
# anchor it finds twice).
T0_ANCHOR='[ "${BASHPID:-$$}" = "$$" ]'
mutant "M20 T0 vs an EXIT trap that also runs in a forked child" "$GUARD" "  $T0_ANCHOR || return 0" '  :' t0_case
mutant "M21 T0 vs an EXIT trap that never cleans up" "$GUARD" "  $T0_ANCHOR || return 0" '  return 0' t0_case
# M22/M23 plant #5019's two halves in a copy of THIS guard, their anchors assembled like M20's: a
# server that keeps its caller's fds (the lock), and an m_t1 that leaves its server running.
FD_CLOSE='exec {n}>&-'
T1_REAP='stub_reap "$TMP/srv1.pid"'
m_t1b() { t1b_case "$1" "$TD_NOKILL"; }
mutant "M22 T1b vs a stubborn server that keeps its caller's fds" "$GUARD" "*) $FD_CLOSE ;;" '*) : ;;' m_t1b
mutant "M23 T1b vs an m_t1 that leaves its server running" "$GUARD" "  $T1_REAP" '  :' m_t1b
m_t4() { : > "$TMP/tdrows/manifest.jsonl"; python3 "$1" rows --out-dir "$TMP/ok" --prompt-list "$TMP/list.jsonl" --manifest "$TMP/tdrows/manifest.jsonl" --engine apr --sha abc --host h --backend gpu --cell-fault "cell teardown FAILED: x" > /dev/null 2>&1; python3 -c 'import json,sys; g=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; g=[r for r in g if r["kind"]=="gen"]; assert g and all(r["refused"] for r in g)' "$TMP/tdrows/manifest.jsonl" 2> /dev/null; }
mutant "M12 T4 vs a teardown fault that does not reach the rows" "$ROUTES_PY" '        if a.cell_fault:' '        if False:' m_t4
side m18 mutant "M18 R5 vs plan.json written only at the end" "$ROUTES_PY" '                save_plan(a.out_dir, p, cells, not_applicable)
' '' killed_sweep
side m19 mutant "M19 R5 vs undriven cells dropped from the rows" "$ROUTES_PY" '        if p.get("complete") is False:' '        if False:' killed_sweep

m_o3() { oracle_assert "$1" "$O3"; }
mutant "M15 O3 vs an unmapped kind silently judged as chat" "$ROUTES_PY" 'return ORACLE_ROUTE_BY_KIND.get(spec["kind"]) if spec else None' 'return ORACLE_ROUTE_BY_KIND.get(spec["kind"], "POST /v1/chat/completions") if spec else None' m_o3
m_s7c() { start normal ok; drive_case x "$1" "POST /api/generate" nonstream p2 4 -; }
mutant "M16 S7c vs a multi-turn prompt sent last-turn-only" "$ROUTES_PY" '    if spec and spec["kind"] in SINGLE_PROMPT_KINDS and turns > 1:' '    if False:' m_s7c
m_s26() { start normal ok --reject-completions-seed; drive_case x "$1" "POST /v1/completions" nonstream p1 4 - --render-url "$URL" --no-completions-seed --temperature 0.7; }
mutant "M25 S26 vs unseeded /v1/completions allowed at non-zero temperature" "$ROUTES_PY" '    if a.temperature != 0:' '    if False:' m_s26
m_o4() { parity_check "$ROUTES_PY" "$1"; }
mutant "M26 O4 vs Rust serve_routes missing POST /v1/messages" "$RUST_ROUTES" '    ("POST /v1/messages", "anthropic_messages"),
' '' m_o4
mutant "M27 S27 vs /v1/responses and /v1/messages sampling_control not stamped" "$ROUTES_PY" '    elif spec["kind"] in ("openai_responses", "anthropic_messages"):' '    elif False:' s27_case
mutant "M24 N1 vs the served name not passed to the sweep" "$CELLS" 'exec "$@" --model="$m"' 'exec "$@"' m_n1
m_x1() { pty_case "$1" "$PX1"; }
mutant "M13 X1 vs no backspace processing" "$PTY_PY" '        prev, t = t, BACKSPACE.sub("", t)' '        prev = t' m_x1
m_x2() { pty_case "$1" "$PX2"; }
mutant "M14 X2 vs a missing echo read as the reply" "$PTY_PY" '        if k < 0:
            return None, (' '        if False:
            return None, (' m_x2

printf -- '--- %s: the rows that ran side by side ---\n' "$PROG"
collect
kill "$SLOW" 2> /dev/null

printf '%s: %d row(s), %d failed\n' "$PROG" "$ROWS" "$FAILS"
[ "$ROWS" -gt 0 ] || { printf '%s: zero rows ran - that is a broken table, not a pass\n' "$PROG" >&2; exit 1; }
[ "$FAILS" -eq 0 ]
