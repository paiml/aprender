#!/usr/bin/env bash
# check_ladder_serve_verdict.sh — a ladder row's `green` must account for the SERVE
# probe, in both directions (#3886).
#
# WHY. `ladder_serve_probe` computes a correct verdict (`[ "$code" = 200 ] || rc=1`)
# and returns it. The caller assigned it to `serve_rc` at two sites and read it at
# none — `grep -n 'serve_rc' scripts/model_ladder.sh` returned exactly two lines, both
# assignments. So every route could fail and the row stayed green:
#
#   lambda @ 87d9d5484   qwen35-0.8b-q4km   green=TRUE   qa_rc=0
#       /v1/completions  cpu+cuda, stream and no-stream  ->  503 503 503 503
#
# That is how #3874 survived to be found by a human reading route data out of a GREEN
# row instead of by this gate, and gx10's `fp16.apr` is green today with six HTTP 500s
# (#3885). A gate that computes the right answer and discards it is a fourth vacuity
# shape, distinct from one that cannot fail, one that cannot pass, and one nothing
# reaches.
#
# WHAT THIS CHECKS, AND WHY IT IS NOT A GREP. It extracts the ROW BUILDER from
# model_ladder.sh and runs it — the shipped code, on crafted rows — then asserts the
# `green` it prints. A rewrite that computes the same verdict differently passes; one
# that stops consulting serve fails. Assert the value, not the flag.
#
# BOTH DIRECTIONS ARE REQUIRED. A condition like this can be written always-false as
# easily as always-true, and an always-false one would reclassify every row in every
# committed receipt. So a healthy row must stay GREEN and each failing shape must go
# RED, and `--self-test` plants the regression to prove the table discriminates.
#
# Exit: 0 all cases as expected · 1 a case landed wrong · 2 could not check.
#       --self-test: 0 when the planted mutation turns this RED, 1 otherwise.
set -euo pipefail

SCRIPT="scripts/model_ladder.sh"
SELF_TEST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --script) [ $# -ge 2 ] || { echo "--script needs a value" >&2; exit 2; }; SCRIPT="$2"; shift 2 ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "check_ladder_serve_verdict: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

command -v ss > /dev/null 2>&1 || { echo "  cannot check: 'ss' is not installed" >&2; exit 2; }

# The row builder, lifted from the script. Anti-vacuity: it must be non-trivial and
# must actually compute `green`, or this check has silently stopped testing anything.
extract_builder() {
  local src="$1" body
  [ -f "$src" ] || { echo "  cannot read $src" >&2; return 2; }
  # Anchored at the start of the assignment. An unanchored `row=$(python3` also matches
  # `qa_row=$(python3` sixty lines earlier — a substring collision that silently
  # extracts the WRONG heredoc, which is what it did on the first run here. (Same shape
  # as `"qwen35".contains("qwen3")` in #3883: a containment test standing in for an
  # identity test.) The `grep -q green` below is what caught it.
  body=$(awk '/^[[:space:]]*row=\$\(python3/{f=1; next} f && /^PY$/{exit} f' "$src")
  if ! grep -q 'green' <<< "$body"; then
    echo "  the extracted row builder does not mention 'green' — this check no longer knows what it is running" >&2
    return 2
  fi
  printf '%s' "$body"
}

# A backend whose serve probe is healthy, and the knobs each case turns.
be_json() { # be_json <probed> <teardown> <http-of-first-route> [chat-rc]
  # #3902: the chat rc is a knob because `chat` and `code` joined the verdict. A row
  # green on every other axis with `chat rc=3` is the live gx10 case.
  local _chat_rc="${4:-0}" _chat_ran=true
  [ "$_chat_rc" = "0" ] || _chat_ran=false
  cat <<JSON
{"cuda":{"ran":true,"fallback":false,"escaped_special":false,"rc":0,
  "verbs":{"run":{"ran":true,"rc":0},"chat":{"ran":$_chat_ran,"rc":$_chat_rc},
           "code":{"ran":true,"rc":0,"backend":"inherited-from-spawned-serve"},
           "serve":{"probed":$1,"teardown":"$2","routes":{
             "/api/chat|stream=false":{"http":$3,"ok":true},
             "/v1/completions|stream=false":{"http":200,"ok":true}}}}}}
JSON
}

QA_OK='{"capability_match":{"passed":true,"skipped":false,"message":"ok"},
        "golden_output":{"passed":true,"skipped":false,"message":"3 golden test cases passed"},
        "gates":{},"gates_failed":[],"gates_reported":2}'

run_row() { # run_row <src> <be-json> [qa-json] -> prints true|false (the row's green)
  local src="$1" be="$2" qa="${3:-$QA_OK}" builder out
  builder=$(extract_builder "$src") || return 2
  out=$(printf '%s' "$builder" \
        | python3 - "rid" "$qa" "$be" 0 1 "deadbeef" "m.gguf" 1 "qwen2" '{"verdict": "fits"}' 2>/dev/null) || {
    echo "  the row builder errored on this input" >&2; return 2; }
  python3 -c 'import json,sys; print(str(json.loads(sys.stdin.read())["green"]).lower())' <<< "$out"
}

# The WHY builder, lifted separately (#3901). A row can be RED with its only cause
# unexplained: #3886 folded serve into `green` and left this builder unchanged, so a
# row red solely on serve printed `unknown`. The verdict moved; the explanation did
# not. Measured live on gx10's fp16 `.apr` row.
extract_why() {
  local src="$1" body
  body=$(awk '/why=.*python3 -c/{f=1; next} f && /^print\(/{print; exit} f' "$src")
  if ! grep -q 'w.append' <<< "$body"; then
    echo "  the extracted why builder does not append reasons — this check no longer knows what it runs" >&2
    return 2
  fi
  # The final line carries the shell's closing `')` after the python. Strip it, or
  # the extracted program ends in an unterminated string literal.
  printf '%s' "$body" | sed "s/')\$//"
}

# A row that is green on EVERY other axis and red only because a serve route 500s.
# Each reason fixture is green on EVERY axis but one, so the reason it produces
# isolates a single cause. The first version omitted `chat`/`code` entirely and the
# reason came back naming three causes — which would have passed a substring check
# while proving nothing about which clause fired.
_verbs_ok='"run":{"ran":true,"rc":0},"chat":{"ran":true,"rc":0},"code":{"ran":true,"rc":0},'
RED_ONLY_ON_SERVE='{"capability_match":{"passed":true,"skipped":false,"message":"ok"},
 "golden_output":{"passed":true,"skipped":false,"message":"ok"},
 "backends":{"cuda":{"ran":true,"fallback":false,"escaped_special":false,"rc":0,
   "verbs":{'"$_verbs_ok"'"serve":{"probed":true,"teardown":"clean","routes":{
     "/v1/completions|stream=false":{"http":500},"/api/chat|stream=false":{"http":200}}}}}}}'

# #3902: green everywhere except `chat`, with serve healthy.
RED_ONLY_ON_CHAT='{"capability_match":{"passed":true,"skipped":false,"message":"ok"},
 "golden_output":{"passed":true,"skipped":false,"message":"ok"},
 "backends":{"cuda":{"ran":true,"fallback":false,"escaped_special":false,"rc":0,
   "verbs":{"run":{"ran":true,"rc":0},"chat":{"ran":false,"rc":3},"code":{"ran":true,"rc":0},
     "serve":{"probed":true,"teardown":"clean","routes":{
       "/v1/completions|stream=false":{"http":200}}}}}}}'

why_of() { # why_of <src> -> the reason line that row would print
  # The builder already reads its row from STDIN, so it just gets piped. (The first
  # version of this helper rebuilt it through `exec` and string-splitting, which is
  # more machinery than the thing under test.)
  local src="$1" fixture="${2:-$RED_ONLY_ON_SERVE}" why
  why=$(extract_why "$src") || return 2
  printf '%s' "$fixture" | python3 -c "$why" 2>/dev/null
}

# A row red ONLY on serve must EXPLAIN itself. `unknown` is the failure this
# guards: the verdict says red and the operator is told nothing.
check_reason() { # check_reason <src> -> 0 explained, 1 not
  local src="$1" got chat
  # #3902: a chat-only red must name the VERB, not fall through to `unknown`.
  chat=$(why_of "$src" "$RED_ONLY_ON_CHAT") || return 2
  case "$chat" in
    *'verb `chat` did not run'*) printf '  ok    %-16s %s\n' "reason:chat" "$chat" ;;
    *) printf '  FAIL  %-16s chat-only red says: %s\n' "reason:chat" "${chat:-empty}"; return 1 ;;
  esac
  got=$(why_of "$src") || return 2
  case "$got" in
    *"serve routes non-200"*)
      printf '  ok    %-16s %s\n' "reason:serve" "$got"; return 0 ;;
    ""|unknown)
      printf '  FAIL  %-16s reason is %s — the row is red and says nothing\n' "reason" "${got:-empty}"; return 1 ;;
    *)
      printf '  FAIL  %-16s reason does not name serve: %s\n' "reason" "$got"; return 1 ;;
  esac
}

# case: <name> <probed> <teardown> <http> <expected green>
CASES='healthy|true|clean|200|0|true
route-503|true|clean|503|0|false
route-500|true|clean|500|0|false
not-probed|false|clean|200|0|false
teardown-failed|true|failed|200|0|false
teardown-undetermined|true|undetermined|200|0|false
chat-rc3|true|clean|200|3|false'

# #3965: a SKIPPED golden gate in the OLD encoding (passed:true, skipped:true, which is
# what apr wrote before #3965 and what existing receipts still carry) must not make a
# healthy row green. Every other axis of this row is healthy, so skipped is the only
# thing that can turn it red.
QA_GOLDEN_SKIPPED='{"capability_match":{"passed":true,"skipped":false,"message":"ok"},
        "golden_output":{"passed":true,"skipped":true,"message":"Skipped: no engine"},
        "gates":{},"gates_failed":[],"gates_reported":2}'

golden_skip_case() { # <src> -> 0 when a skipped golden gate keeps the row red
  local got
  got=$(run_row "$1" "$(be_json true clean 200 0)" "$QA_GOLDEN_SKIPPED") || return 2
  if [ "$got" = "false" ]; then
    printf '  ok    %-16s green=%s\n' "golden-skipped" "$got"; return 0
  fi
  printf '  FAIL  %-16s green=%s, expected false — a skipped golden gate counted as a pass (#3965)\n' "golden-skipped" "$got"; return 1
}

run_table() { # run_table <src> -> 0 all as expected, 1 otherwise
  local src="$1" rc=0 name probed td http want got
  while IFS='|' read -r name probed td http chatrc want; do
    [ -n "$name" ] || continue
    got=$(run_row "$src" "$(be_json "$probed" "$td" "$http" "$chatrc")") || return 2
    if [ "$got" = "$want" ]; then
      printf '  ok    %-16s green=%s\n' "$name" "$got"
    else
      printf '  FAIL  %-16s green=%s, expected %s\n' "$name" "$got" "$want"
      rc=1
    fi
  done <<< "$CASES"
  return $rc
}

# #7073: the shipped probe against a serve that 404s a model name it does not serve, as apr serve does.
# The health wait here stands in for the shipped one, which check_ladder_serve_teardown.sh judges. No row
# here is about a stall, so it waits by the clock, which costs nothing while the fake answers: the four probes of
# the case share 120 s of bash SECONDS (a jump of the clock counts).
# The probe draws its own port, and another process can hold it. So only an answer from the server
# this run started counts (never a listener of somebody else), and a taken port runs the whole probe again on
# a new one, 5 draws in all. Rows are still decided by time where a request has a limit: a server that needs
# more than the case has left, or an answer later than the limits of the shipped probe's own requests, is red.
probe_run() { # probe_run <script> <fake mode> <seconds the case has left> -> the probe's JSON
  SRC="$1" MODE="$2" LEFT="$3" bash -c '
    . <(sed -n "/^ladder_serve_probe() {/,/^}/p" "$SRC"); declare -F ladder_serve_probe > /dev/null || exit 3
    apr_locked() { FAKE_APR_MODE=$MODE exec python3 scripts/lib/model_ladder_cells_produce_cases/fake_apr.py "$@"; }
    ladder_serve_wait_health() { # <pid> <port> <log> <stall-s> <ceiling-s>
      local listener from=$SECONDS
      while (( SECONDS - from < $5 )); do
        listener=$(ss -tlnpH "sport = :$2" 2> /dev/null)
        case "$listener" in *"pid=$1,"*) curl -sf --max-time 2 "http://127.0.0.1:$2/health" > /dev/null && { echo "ready 0"; return; } ;; esac
        # alive is asked before the log is read: a server can write why and end between the two looks
        local gone=0; kill -0 "$1" 2> /dev/null || gone=1
        grep -q "Address already in use" "$3" && { echo "$2" > "$WORK/port-taken"; echo "died $(( SECONDS - from ))"; return; }
        (( gone == 0 )) || { echo "died $(( SECONDS - from ))"; return; }
        sleep 0.2
      done
      : > "$WORK/never"; echo "ceiling $(( SECONDS - from ))"
    }
    ladder_serve_teardown() { kill "$1"; wait "$1" 2>/dev/null; echo clean; }
    serve_route_bad() { :; }; json_str_or_null() { cat > /dev/null; echo null; }; serve_log_tail() { tail -n 1 "$1"; }
    SERVE_STALL_S=120 SERVE_CEILING_S=$LEFT WORK=$(mktemp -d) || exit 2
    trap '\''rm -rf "${WORK:?}"'\'' EXIT
    for _ in 1 2 3 4 5; do
      rm -f "$WORK/port-taken"; ladder_serve_probe m.gguf --gpu rid cuda > "$WORK/answer"; rc=$?
      [ -e "$WORK/port-taken" ] || break
    done
    cat "$WORK/answer"
    [ ! -e "$WORK/port-taken" ] || echo "every drawn port was taken, the last one: $(< "$WORK/port-taken")"
    [ ! -e "$WORK/never" ] || echo "the fake server did not answer /health within the case'\''s time"
    exit "$rc"' 2> /dev/null
}

check_served_name() {
  local src="$1" end=$((SECONDS + 120)) good good_rc=0 quoted quoted_rc=0 unnamed unnamed_rc=0 null_out null_rc=0
  good=$(probe_run "$src" good "$((end - SECONDS))") || good_rc=$?
  quoted=$(probe_run "$src" quote-id "$((end - SECONDS))") || quoted_rc=$?
  unnamed=$(probe_run "$src" unnamed "$((end - SECONDS))") || unnamed_rc=$?
  null_out=$(probe_run "$src" null-id "$((end - SECONDS))") || null_rc=$?
  if [ "$good_rc" -eq 0 ] && grep -q '"ok":true' <<< "$good" && ! grep -q '"ok":false' <<< "$good" \
    && [ "$quoted_rc" -eq 0 ] && grep -q '"ok":true' <<< "$quoted" && ! grep -q '"ok":false' <<< "$quoted"; then
    printf '  ok    %-16s every route answers 200 (incl. quoted/escaped id)\n' "served-name"
  else
    printf '  FAIL  %-16s good(%d)=%s quoted(%d)=%s\n' "served-name" "$good_rc" "$good" "$quoted_rc" "$quoted"; return 1
  fi
  case "$unnamed|$null_out" in
    *'"probed":false'*'did not name the model it serves'*'|'*'"probed":false'*'did not name the model it serves'*)
      [ "$unnamed_rc" -ne 0 ] && [ "$null_rc" -ne 0 ] && { printf '  ok    %-16s probed=false on empty and null id\n' "no-served-name"; return 0; } ;;
  esac
  printf '  FAIL  %-16s unnamed(%d)=%s null(%d)=%s\n' "no-served-name" "$unnamed_rc" "$unnamed" "$null_rc" "$null_out"; return 1
}

if [ "$SELF_TEST" = 1 ]; then
  [ -f "$SCRIPT" ] || { echo "cannot read $SCRIPT" >&2; exit 2; }
  mutant=$(mktemp); trap 'rm -f "$mutant"' EXIT
  # The regression this exists to catch: green stops consulting serve.
  sed 's/ and serve_ok(v)//' "$SCRIPT" > "$mutant"
  if cmp -s "$SCRIPT" "$mutant"; then
    echo 'SELF-TEST INCONCLUSIVE: the mutation changed nothing — green does not consult serve_ok in' "$SCRIPT" >&2
    exit 1
  fi
  echo "self-test: the shipped script"
  if run_table "$SCRIPT"; then echo "  GREEN (expected)"; else
    echo "SELF-TEST FAILED: the shipped script is already red" >&2; exit 1; fi
  echo "self-test: the mutant (green no longer consults serve)"
  if run_table "$mutant" > /dev/null 2>&1; then
    echo "SELF-TEST FAILED: the mutant passed the table — this check does not discriminate" >&2; exit 1
  else
    echo "  RED (expected)"
  fi
  # Mutant C (#3901): the verdict keeps serve, the EXPLANATION loses it — which is
  # exactly the state #3886 shipped and gx10 measured as `[FAIL] … unknown`.
  mutant_c=$(mktemp); trap 'rm -f "$mutant" "$mutant_c"' EXIT
  sed '/serve routes non-200/d' "$SCRIPT" > "$mutant_c"
  if cmp -s "$SCRIPT" "$mutant_c"; then
    echo "SELF-TEST INCONCLUSIVE: mutant C changed nothing" >&2; exit 1
  fi
  echo "self-test: the shipped script explains a serve-only red"
  check_reason "$SCRIPT" > /dev/null || { echo "SELF-TEST FAILED: shipped script does not explain it" >&2; exit 1; }
  echo "  GREEN (expected)"
  echo "self-test: mutant C (verdict keeps serve, explanation drops it)"
  if check_reason "$mutant_c" > /dev/null 2>&1; then
    echo "SELF-TEST FAILED: mutant C still explained the red — a row could go red saying nothing" >&2; exit 1
  else
    echo "  RED (expected)"
  fi

  # Mutant D (#3902): the verdict stops consulting the other two verbs — the state
  # that shipped in #3886, where serve was folded in and its two siblings were not.
  mutant_d=$(mktemp); trap 'rm -f "$mutant" "$mutant_c" "$mutant_d" "$mutant_e"' EXIT
  sed 's/ and verb_ok(v, "chat") and verb_ok(v, "code")//' "$SCRIPT" > "$mutant_d"
  if cmp -s "$SCRIPT" "$mutant_d"; then
    echo "SELF-TEST INCONCLUSIVE: mutant D changed nothing" >&2; exit 1
  fi
  echo "self-test: mutant D (green no longer consults chat/code)"
  if run_table "$mutant_d" > /dev/null 2>&1; then
    echo "SELF-TEST FAILED: mutant D passed the table — a chat-only failure would stay green" >&2; exit 1
  else
    echo "  RED (expected)"
  fi

  # Mutant E (#3902): the verdict keeps the verbs, the EXPLANATION drops them —
  # #3901's shape applied to the new axis, planted deliberately this time.
  mutant_e=$(mktemp)
  sed '/verb `%s` did not run/d' "$SCRIPT" > "$mutant_e"
  if cmp -s "$SCRIPT" "$mutant_e"; then
    echo "SELF-TEST INCONCLUSIVE: mutant E changed nothing" >&2; exit 1
  fi
  echo "self-test: mutant E (verdict keeps chat/code, explanation drops them)"
  if check_reason "$mutant_e" > /dev/null 2>&1; then
    echo "SELF-TEST FAILED: mutant E still explained a chat-only red" >&2; exit 1
  else
    echo "  RED (expected)"
  fi

  # Mutant F & G (#7073): served-model discovery hardcoded or fail-closed guard dropped.
  mutant_f=$(mktemp); mutant_g=$(mktemp); trap 'rm -f "$mutant" "$mutant_c" "$mutant_d" "$mutant_e" "$mutant_f" "$mutant_g"' EXIT
  sed "s|jq -ser '.*tojson'|printf '\"q\"'|" "$SCRIPT" > "$mutant_f"
  sed 's/if \[ -z "\$served_json" \]; then/if false; then/' "$SCRIPT" > "$mutant_g"
  cmp -s "$SCRIPT" "$mutant_f" && { echo "SELF-TEST INCONCLUSIVE: mutant F changed nothing" >&2; exit 1; }
  cmp -s "$SCRIPT" "$mutant_g" && { echo "SELF-TEST INCONCLUSIVE: mutant G changed nothing" >&2; exit 1; }
  bash -n "$mutant_f" && bash -n "$mutant_g" || { echo "SELF-TEST INCONCLUSIVE: mutant is invalid bash" >&2; exit 1; }
  check_served_name "$SCRIPT" > /dev/null || { echo "SELF-TEST FAILED: shipped script failed check_served_name" >&2; exit 1; }
  if check_served_name "$mutant_f" > /dev/null 2>&1; then
    echo "SELF-TEST FAILED: mutant F (hardcoded model name) passed check_served_name" >&2; exit 1
  fi
  if check_served_name "$mutant_g" > /dev/null 2>&1; then
    echo "SELF-TEST FAILED: mutant G (no empty-model guard) passed check_served_name" >&2; exit 1
  fi

  echo "self-test: PASS — red on all six plantings: verdict/explanation x serve/verbs + served-name/fail-closed"
  exit 0
fi

echo "ladder serve verdict: a row's green must account for the serve probe ($SCRIPT)"
if run_table "$SCRIPT" && check_reason "$SCRIPT" && golden_skip_case "$SCRIPT" && check_served_name "$SCRIPT"; then
  echo "OK: a healthy serve keeps a row green; a non-200, an unprobed serve and a failed teardown each redden it AND say why"
  exit 0
else
  rc=$?
  [ "$rc" = 2 ] && exit 2
  echo "FAIL: the row's green does not account for the serve probe (#3886)"
  exit 1
fi
