#!/usr/bin/env bash
# check_ladder_cells_producer.sh — the cells[] PRODUCER (#3712 row B) against its own JUDGE.
#
# scripts/lib/model_ladder_cells_produce.py writes the receipt's `cells[]`;
# scripts/lib/model_ladder_cells.py judges them. This runs the producer end to end
# against a fake `apr` (scripts/lib/model_ladder_cells_produce_cases/fake_apr.py,
# one defect per FAKE_APR_MODE), hands the rows to the judge, and asserts the
# verdict each defect must draw. No GPU, no model: seconds.
#
# Then every producer rule is deleted in a copy and the case that proves it must
# turn RED — a case table that stays green under its own mutant proves nothing.
#
#   bash scripts/check_ladder_cells_producer.sh     # 0 all cases + all mutants as expected · 1 otherwise
set -uo pipefail
case "${1:-}" in -h|--help) printf "Usage: %s\n" "$0"; exit 2 ;; esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2
WORK=$(mktemp -d) || exit 2
# The producer starts each fake `apr serve` with start_new_session (its own process group), so a
# producer killed by a timeout or a step deadline never takes its serve with it: fake_apr.py then
# serves forever on the runner (infra saw 11 left on one host, 5 on another, #4919). On exit, kill every
# process whose argv names a path under this run's own mktemp WORK dir -- matched on that unique dir,
# never on a name pattern -- then remove it.
reap_work() {
  local p cmd
  for p in /proc/[0-9]*; do
    [ "${p#/proc/}" = "$$" ] && continue
    cmd=$(tr '\0' ' ' 2>/dev/null < "$p/cmdline") || continue
    case "$cmd" in *"$WORK/"*) kill -TERM "${p#/proc/}" 2>/dev/null ;; esac
  done
  rm -rf "${WORK:?}"
}
trap reap_work EXIT
# EXIT does not run on SIGKILL (a cancelled or timed-out job): a detached watcher repeats the sweep once this shell is gone
# (8 fake serves leaked on lambda, 2026-10-21). The dir is removed by the same name, never by a pattern.
( setsid bash -c 'while kill -0 "$1" 2>/dev/null; do sleep 2; done
  for p in /proc/[0-9]*; do c=$(tr "\0" " " 2>/dev/null < "$p/cmdline") || continue; case "$c" in *"$2/"*) kill -TERM "${p#/proc/}" 2>/dev/null ;; esac; done
  rm -rf -- "${2:?}"' _ "$$" "$WORK" < /dev/null > /dev/null 2>&1 & )
FAKE="$ROOT/scripts/lib/model_ladder_cells_produce_cases/fake_apr.py"

cat > "$WORK/ladder.yaml" <<'EOF'
ladder:
  hosts: [{id: t, required: true}]
  cells:
    verbs: [run, chat, serve, code]
    long_rungs_for: {families: [qwen2], representatives: {}}
EOF
cat > "$WORK/rungs.json" <<'EOF'
{"schema": "apr-release-context-rungs/v1",
 "consumers": [{"consumer": "c", "max_prompt_tokens": 7000}],
 "rungs": [{"id": "4k", "tokens": 4096}, {"id": "8k", "tokens": 8192}]}
EOF
printf '{"file":"m.gguf","sha256":"%064d","bytes":1000}\n' 0 > "$WORK/inventory.jsonl"
printf 'm.gguf|%s/m.gguf\n' "$WORK" > "$WORK/models.txt"
printf '{"schema": "apr-release-context-rungs/v1", "rungs": []}\n' > "$WORK/rungs-empty.json"
: > "$WORK/m.gguf"

# run_case <lib-dir> <mode> -> prints the case's verdict lines (the harness below)
run_case() {
  local lib=$1 mode=$2 d
  d=$(mktemp -d "$WORK/$2.XXXXXX") || { echo "MKTEMP-FAIL"; return; }
  FAKE_APR_MODE=$mode python3 "$lib/model_ladder_cells_produce.py" enrich --apr "$FAKE" \
      --inventory "$WORK/inventory.jsonl" --models "$WORK/models.txt" --out "$d/inv.jsonl" > /dev/null 2>&1 \
      || { echo "ENRICH-CRASH"; return; }
  FAKE_APR_MODE=$mode python3 "$lib/model_ladder_cells_produce.py" measure --apr "$FAKE" \
      --inventory "$d/inv.jsonl" --models "$WORK/models.txt" --ladder "$WORK/ladder.yaml" \
      --rungs "$WORK/rungs.json" --work "$d" --timeout 60 --serve-ceiling 30 --out "$d/cells.json" > /dev/null 2>&1 \
      || { echo "MEASURE-CRASH"; return; }
  python3 - "$lib" "$WORK/ladder.yaml" "$WORK/rungs.json" "$d/inv.jsonl" "$d/cells.json" <<'PY'
import json, sys, yaml
sys.path.insert(0, sys.argv[1])
import model_ladder_cells as J
L = yaml.safe_load(open(sys.argv[2]))["ladder"]
inv = [json.loads(l) for l in open(sys.argv[4]) if l.strip()]
cells = json.load(open(sys.argv[5]))
R = {"inventory": inv, "cells": cells, "gpu_mem_total_bytes": 24564 * 1024 * 1024}
lines = []
J.judge(L, {"t": R}, json.load(open(sys.argv[3])), lines.append)
for l in lines:
    print("JUDGE " + l)
v = lambda verdict, verb=None: sum(c["verdict"] == verdict and (verb is None or c["verb"] == verb) for c in cells)
print(f"ROWS {len(cells)} PASS {v('pass')} REFUSED {v('refused')} RUNPASS {v('pass', 'run')} FELLBACK {sum(c.get('fallback') is True for c in cells)}")
print("MINPT " + str(min((c["prompt_tokens"] or 0) - (4096 if c["context"] == "4k" else 8192) for c in cells)))
print("INV " + json.dumps({k: inv[0].get(k) for k in ("arch", "context_length", "thinking_modes", "kv_bytes_per_token")}))
PY
}

# expect <lib> <label> <mode> <python-bool over `out` (the case's printed lines, one string)>
bad=0
SEQ=0
expect() {
  local lib=$1 label=$2 mode=$3 pred=$4 out
  out=$(run_case "$lib" "$mode")
  if python3 -c 'import sys; out = sys.stdin.read(); sys.exit(0 if eval(sys.argv[1]) else 1)' "$pred" <<< "$out"; then
    printf 'ok    %s\n' "$label"; return 0
  fi
  printf 'FAIL  %s\n%s\n' "$label" "$(sed 's/^/        /' <<< "$out" | head -12)"; return 1
}

# measure_rc <lib> <label> <want-rc> <extra measure args...> -> the quorum-2 guards (#3715): a --only that names
# no inventory model, and a rungs file the judge FAILs, must each refuse -- never write "0 row(s)" at rc 0.
measure_rc() {
  local lib=$1 label=$2 want=$3 d rc; shift 3
  SEQ=$((SEQ + 1)); d="$WORK/rc.$SEQ"; mkdir "$d" || return 1
  FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" enrich --apr "$FAKE" \
      --inventory "$WORK/inventory.jsonl" --models "$WORK/models.txt" --out "$d/inv.jsonl" > /dev/null 2>&1
  FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" measure --apr "$FAKE" \
      --inventory "$d/inv.jsonl" --models "$WORK/models.txt" --ladder "$WORK/ladder.yaml" \
      --work "$d" --timeout 60 --serve-ceiling 30 --out "$d/cells.json" "$@" > "$d/log" 2>&1
  rc=$?
  if [ "$rc" = "$want" ] && { [ "$want" = 0 ] || grep -q 'cells: refused' "$d/log"; }; then
    printf 'ok    %s\n' "$label"; return 0
  fi
  printf 'FAIL  %s (rc %s, want %s)\n%s\n' "$label" "$rc" "$want" "$(sed -n '$p' < "$d/log" | sed 's/^/        /')"; return 1
}

# offmode <lib> -> an off-mode prompt is sized by the OFF budget: with a thinking budget that leaves the on-mode
# prompt below the 4k rung, every off-mode row still reaches its rung's count (quorum 2 finding 3, #3715).
offmode() {
  local lib=$1 d
  SEQ=$((SEQ + 1)); d="$WORK/off.$SEQ"; mkdir "$d" || return 1
  FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" enrich --apr "$FAKE" \
      --inventory "$WORK/inventory.jsonl" --models "$WORK/models.txt" --out "$d/inv.jsonl" > /dev/null 2>&1
  FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" measure --apr "$FAKE" \
      --inventory "$d/inv.jsonl" --models "$WORK/models.txt" --ladder "$WORK/ladder.yaml" \
      --rungs "$WORK/rungs.json" --work "$d" --timeout 60 --serve-ceiling 30 --max-tokens-thinking 30000 \
      --out "$d/cells.json" > /dev/null 2>&1
  if python3 - "$d/cells.json" <<'PY2'
import json, sys
rows = [c for c in json.load(open(sys.argv[1])) if c["thinking"] == "off" and c["verb"] == "run"]
need = {"4k": 4096, "8k": 8192}
sys.exit(0 if rows and all((c["prompt_tokens"] or 0) >= need[c["context"]] for c in rows) else 1)
PY2
  then printf 'ok    %s\n' "offmode: an off-mode prompt leaves room for the off budget only, and reaches its rung"; return 0; fi
  printf 'FAIL  %s\n' "offmode: an off-mode prompt was sized by the thinking budget and fell below its rung"; return 1
}

# selflock <lib> -> under the GPU lock, the producer never waits on ITSELF: `apr serve` holds the lock for its whole
# life, so a serve kept up across rungs made the next rung's locked `apr run` wait --lock-wait and be refused (rc 75),
# and every cell after it (09-28 gx10 pilot, #3715). With a 3 s wait, every owed row must still be measured.
selflock() {
  local lib=$1 d
  SEQ=$((SEQ + 1)); d="$WORK/lock.$SEQ"; mkdir "$d" || return 1
  FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" enrich --apr "$FAKE" \
      --inventory "$WORK/inventory.jsonl" --models "$WORK/models.txt" --out "$d/inv.jsonl" > /dev/null 2>&1
  FAKE_APR_MODE=good timeout 300 python3 "$lib/model_ladder_cells_produce.py" measure --apr "$FAKE" \
      --inventory "$d/inv.jsonl" --models "$WORK/models.txt" --ladder "$WORK/ladder.yaml" \
      --rungs "$WORK/rungs.json" --work "$d" --timeout 60 --serve-ceiling 30 \
      --lock "$d/gpu.lock" --lock-wait 3 --out "$d/cells.json" > "$d/log" 2>&1
  if python3 - "$d/cells.json" <<'PY3'
import json, sys
cells = json.load(open(sys.argv[1]))
ok = len(cells) == 16 and all(c["verdict"] == "pass" for c in cells) and not [c for c in cells if c.get("rc") == 75]
sys.exit(0 if ok else 1)
PY3
  then printf 'ok    %s\n' "selflock: under the GPU lock, a serve never holds it while the next rung's run waits (16 rows, all measured)"; return 0; fi
  printf 'FAIL  %s\n' "selflock: the producer waited on its own serve's GPU lock and refused its own cells"; return 1
}

# declaim <lib> -> a cells.declaimed arch x host is not measured on that host, and IS on every other (#4590):
# hours of cells must not be spent on a claim the release does not make, nor may the entry leak to other hosts.
declaim() {
  local lib=$1 d n_t n_u
  SEQ=$((SEQ + 1)); d="$WORK/dec.$SEQ"; mkdir "$d" || return 1
  sed -e 's/^    verbs:/    declaimed: [{arch: qwen2, host: t, issue: 4590, until: "0.70.1", why: fixture}]\n    verbs:/' \
      -e 's/hosts: \[{id: t, required: true}\]/hosts: [{id: t, required: true}, {id: u, required: true}]/' \
    "$WORK/ladder.yaml" > "$d/ladder.yaml"
  FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" enrich --apr "$FAKE" \
      --inventory "$WORK/inventory.jsonl" --models "$WORK/models.txt" --out "$d/inv.jsonl" > /dev/null 2>&1
  for h in t u; do
    FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" measure --apr "$FAKE" \
        --inventory "$d/inv.jsonl" --models "$WORK/models.txt" --ladder "$d/ladder.yaml" \
        --rungs "$WORK/rungs.json" --work "$d" --timeout 60 --serve-ceiling 30 --host "$h" \
        --out "$d/cells-$h.json" > "$d/log-$h" 2>&1 || { printf 'FAIL  declaim: measure --host %s crashed\n' "$h"; return 1; }
  done
  n_t=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$d/cells-t.json")
  n_u=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$d/cells-u.json")
  if [ "$n_t" = 0 ] && [ "$n_u" = 16 ] && grep -q 'DECLAIMED on t' "$d/log-t"; then
    printf 'ok    %s\n' "declaim: a de-claimed arch is not measured on its host (0 rows) and is on another (16 rows)"; return 0
  fi
  printf 'FAIL  %s (t=%s rows, u=%s rows)\n' "declaim: the de-claim was ignored on its host or leaked to another" "$n_t" "$n_u"; return 1
}

# admit <lib> -> per-cell memory admission (#6211): a host that says no gets every cell recorded not_measured with the
# reason and NEVER run (the fake apr logs each call); a host that says yes measures all 16. One probe per refusal axis.
admit() {
  local lib=$1 d name probe ok=0
  SEQ=$((SEQ + 1)); d="$WORK/adm.$SEQ"; mkdir "$d" || return 1
  FAKE_APR_MODE=good python3 "$lib/model_ladder_cells_produce.py" enrich --apr "$FAKE" \
      --inventory "$WORK/inventory.jsonl" --models "$WORK/models.txt" --out "$d/inv.jsonl" > /dev/null 2>&1
  for name in jobs swap mem need unmeasured unreadable ok; do
    inv=$d/inv.jsonl; hr=
    case $name in
      ok) probe='{"mem_available": 68719476736, "swap_total": 8589934592, "swap_free": 8589934592, "runner_jobs": 0}' ;;
      jobs) probe='{"mem_available": 68719476736, "swap_total": 8589934592, "swap_free": 8589934592, "runner_jobs": 2}' ;;
      swap) probe='{"mem_available": 68719476736, "swap_total": 8589934592, "swap_free": 85899345, "runner_jobs": 0}' ;;
      mem) probe='{"mem_available": 1048576, "swap_total": 8589934592, "swap_free": 8589934592, "runner_jobs": 0}' ;;
      need) probe='{"mem_available": 1, "swap_total": 8589934592, "swap_free": 8589934592, "runner_jobs": 0}'; hr='--admit-headroom-gib 0' ;;
      unmeasured) probe='{"mem_available": 68719476736, "swap_total": 8589934592, "swap_free": 8589934592, "runner_jobs": 0}'
        python3 -c 'import json,sys;[print(json.dumps({k:v for k,v in json.loads(l).items() if k!="kv_bytes_per_token"})) for l in open(sys.argv[1])]' "$d/inv.jsonl" > "$d/inv-unm.jsonl"; inv=$d/inv-unm.jsonl ;;
      unreadable) probe='{"mem_available": null, "swap_total": 0, "swap_free": 0, "runner_jobs": 0}' ;;
    esac
    printf '%s\n' "$probe" > "$d/$name.probe"
    : > "$d/calls.$name"
    FAKE_APR_MODE=good FAKE_APR_LOG="$d/calls.$name" python3 "$lib/model_ladder_cells_produce.py" measure --apr "$FAKE" \
        --inventory "$inv" --models "$WORK/models.txt" --ladder "$WORK/ladder.yaml" \
        --rungs "$WORK/rungs.json" --work "$d" --timeout 60 --serve-ceiling 30 --admit $hr --admit-probe-file "$d/$name.probe" \
        --out "$d/cells-$name.json" > "$d/log-$name" 2>&1 || { printf 'FAIL  admit: measure (%s) crashed\n' "$name"; return 1; }
    if ! python3 - "$name" "$d/cells-$name.json" "$d/calls.$name" <<'PY4'
import json, sys
name, cells, calls = sys.argv[1], json.load(open(sys.argv[2])), open(sys.argv[3]).read()
nm = [c for c in cells if c["verdict"] == "not_measured"]
if name == "ok":
    good = len(cells) == 16 and not nm and all(c["verdict"] == "pass" for c in cells)
else:
    good = len(cells) == 16 and len(nm) == 16 and all(c["reason"].startswith("admission:") for c in nm) and not calls.strip()
if not good:
    print(f"FAIL  admit[{name}]: {len(cells)} rows, {len(nm)} not_measured, apr calls: {len(calls.split())}")
    sys.exit(1)
PY4
    then
      ok=1
      [ "${ADMIT_FAIL_FAST:-0}" = 1 ] && return 1
    fi
  done
  [ "$ok" = 0 ] && { printf 'ok    %s\n' "admit: a host that says no defers every cell as not_measured without running apr; one that says yes measures all 16"; return 0; }
  return 1
}

CASE_NAMES=(enrich good unnamed codenull fellback noneedle noclose refuse undercount only-rung only-model rungs-empty offmode selflock declaim admit)

is_valid_case() {
  local c
  for c in "${CASE_NAMES[@]}"; do
    [ "$c" = "$1" ] && return 0
  done
  return 1
}

run_named_case() { # run_named_case <lib> <case-name>
  local lib=$1 cname=$2 rj="$WORK/rungs.json"
  case "$cname" in
    enrich)
      expect "$lib" "enrich derives the owed-set terms from the header (arch, context, both thinking modes, KV)" good \
        '"\"arch\": \"qwen2\"" in out and "\"context_length\": 32768" in out and "[\"off\", \"on\"]" in out and "\"kv_bytes_per_token\": 57344" in out' ;;
    good)
      expect "$lib" "good: every owed cell has ONE row (2 rungs x 4 verbs x 2 modes), all pass (code too: its envelope names the backend, #3719)" good \
        '"cells: 16 owed, 16 pass" in out and "ROWS 16 PASS 16 " in out and not [l for l in out.splitlines() if l.startswith("JUDGE FAIL")]' ;;
    codenull)
      expect "$lib" "codenull: apr code's envelope says backend null, so its cells are not established and not a pass" codenull \
        '"cells: 16 owed, 12 pass" in out and len([l for l in out.splitlines() if l.startswith("JUDGE FAIL") and "code/" in l and "backend None" in l]) == 4' ;;
    fellback)
      expect "$lib" "fellback: a cpu run after asking for gpu is not a pass (code too)" fellback \
        '"FELLBACK 16" in out and "cells: 16 owed, 0 pass" in out and "code/off/4k '"'"'pass'"'"' is not a pass: backend '"'"'cpu'"'"', fell back" in out' ;;
    noneedle)
      expect "$lib" "noneedle: an answer without the token-0 needle is not a pass" noneedle '"RUNPASS 0" in out' ;;
    noclose)
      expect "$lib" "noclose: a think block that never closes is not a pass" noclose '"thinking never closed" in out' ;;
    refuse)
      expect "$lib" "refuse: a pre-load capacity refusal is a refused row with apr's arithmetic" refuse '"REFUSED 8" in out and "REFUSED without" not in out' ;;
    undercount)
      expect "$lib" "undercount: a denser tokenizer than guessed still reaches every rung's count" undercount \
        'int(out.split("MINPT ")[1].split()[0]) >= 0' ;;
    only-rung)
      measure_rc "$lib" "only-rung: --only naming a rung id (no inventory model) refuses, rc 2" 2 --rungs "$rj" --only 4k ;;
    only-model)
      measure_rc "$lib" "only-model: --only naming the inventory model measures it, rc 0" 0 --rungs "$rj" --only inv:m.gguf ;;
    rungs-empty)
      measure_rc "$lib" "rungs-empty: a rungs file the judge FAILs refuses by name, never 0 rows" 1 --rungs "$WORK/rungs-empty.json" ;;
    unnamed)
      expect "$lib" "unnamed: a serve that names no model fails its cells, saying so; no default name is sent" unnamed \
        'len([l for l in out.splitlines() if l.startswith("JUDGE FAIL") and "serve/" in l and "did not name the model it serves" in l]) == 4' ;;
    offmode) offmode "$lib" ;;
    selflock) selflock "$lib" ;;
    declaim) declaim "$lib" ;;
    admit) admit "$lib" ;;
    *) printf 'FAIL  unknown case %s\n' "$cname"; return 1 ;;
  esac
}

MUT_JOBS="${MUTANT_JOBS:-4}"
case "$MUT_JOBS" in ''|*[!0-9]*|0) echo "FAIL  MUTANT_JOBS='$MUT_JOBS' is not a positive integer"; exit 2 ;; esac

# Real cases: run ALL 16 cases in parallel (bounded by MUT_JOBS, NO fail-fast), print in declaration order.
cases_parallel() { # cases_parallel <lib> -> 0 all 16 as expected
  local lib=$1 idx=0 cname r=0 crc
  for cname in "${CASE_NAMES[@]}"; do
    idx=$((idx + 1))
    while [ "$(jobs -rp | wc -l)" -ge "$MUT_JOBS" ]; do wait -n || true; done
    (
      SEQ=$((idx * 100))
      case_rc=0
      run_named_case "$lib" "$cname" || case_rc=$?
      printf '%d\n' "$case_rc" > "$WORK/crc.$idx"
    ) > "$WORK/cres.$idx" 2>&1 &
  done
  wait
  idx=1
  while [ "$idx" -le "${#CASE_NAMES[@]}" ]; do
    if [ -s "$WORK/cres.$idx" ]; then
      cat "$WORK/cres.$idx"
      crc=$(cat "$WORK/crc.$idx" 2>/dev/null || true)
      if [ "$crc" != "0" ]; then
        [ -n "$crc" ] || echo "FAIL  case #$idx (${CASE_NAMES[$((idx - 1))]}) left no exit status -- its verdict is unknown"
        r=1
      fi
    else
      echo "FAIL  case #$idx left no result -- its verdict is unknown"
      r=1
    fi
    idx=$((idx + 1))
  done
  return "$r"
}

# Mutant check: run the likely killer case first (fail-fast), then EVERY remaining case if it passes.
# A surviving mutant STILL executes all 16 cases; zero checks are ever weakened.
cases_mutant() { # cases_mutant <lib> [hint-case] -> 0 only if ALL 16 cases pass
  local lib=$1 hint=${2:-} cname
  export ADMIT_FAIL_FAST=1
  if [ -n "$hint" ]; then
    if ! is_valid_case "$hint"; then
      printf 'FAIL  unknown hint case %s\n' "$hint"
      return 2
    fi
    run_named_case "$lib" "$hint" || return 1
  fi
  for cname in "${CASE_NAMES[@]}"; do
    [ "$cname" = "$hint" ] && continue
    run_named_case "$lib" "$cname" || return 1
  done
  return 0
}

echo "== cases"
cases_parallel "$ROOT/scripts/lib" || bad=1

echo "== mutants (each must turn a case RED)"
# Mutants are independent (own lib copy under $WORK/mut-NAME, own SEQ range so no case dir is
# shared), so they run MUT_JOBS at a time; verdict lines are printed in declaration order.
MUT_N=0
mutant() { # mutant <name> <sed-expr> [first-case-hint]
  local mname=$1 expr=$2 hint=${3:-} idx
  MUT_N=$((MUT_N + 1))
  idx=$MUT_N
  while [ "$(jobs -rp | wc -l)" -ge "$MUT_JOBS" ]; do wait -n || true; done
  (
    SEQ=$((100000 + idx * 1000)); bad=0
    md="$WORK/mut-$mname"
    mkdir -p "$md"
    cp scripts/lib/model_ladder_cells.py "$md/"
    sed "$expr" scripts/lib/model_ladder_cells_produce.py > "$md/model_ladder_cells_produce.py"
    if [ -n "$hint" ] && ! is_valid_case "$hint"; then
      echo "FAIL  mutant $mname has unknown hint case '$hint'"; printf '1\n' > "$WORK/mrc.$idx"
    elif cmp -s scripts/lib/model_ladder_cells_produce.py "$md/model_ladder_cells_produce.py"; then
      echo "FAIL  mutant $mname did not apply -- it proves nothing"; printf '1\n' > "$WORK/mrc.$idx"
    elif cases_mutant "$md" "$hint" > "$md/out" 2>&1; then
      echo "FAIL  mutant $mname SURVIVED every case"; printf '1\n' > "$WORK/mrc.$idx"
    else
      echo "ok    mutant $mname killed by: $(grep -m1 '^FAIL' "$md/out" | cut -c7-)"
      printf '0\n' > "$WORK/mrc.$idx"
    fi
  ) > "$WORK/mres.$idx" 2>&1 &
}
# Dispatch the slowest mutant (serve-inline: exercises flock --lock-wait 3) first so it overlaps the rest.
mutant serve-inline 's/deferred.append((len(rows) - 1, prompt, mode, budget, measured))/a.serve = getattr(a, "serve", None) or Serve(R, path, a.serve_ceiling); rows[-1] = measure_serve(a.serve, prompt, mode, budget, rows[-1], R.timeout)/' selflock
mutant needle     's/    if NEEDLE_WORD not in answer:/    if False:/' noneedle
mutant fallback   's/row\["fallback"\] = be.get("fell_back")/row["fallback"] = False/' fellback
mutant code-backend 's/    be = doc.get("backend") or {}/    be = {}/' good
mutant retry      's/for _attempt in range(3):/for _attempt in range(1):/' undercount
mutant owed-set   's/for rid, tok in J.owed_rungs(item, rungs, C.get("long_rungs_for") or {}, consumer_max):/for (rid, tok), _one in zip(J.owed_rungs(item, rungs, C.get("long_rungs_for") or {}, consumer_max), range(1)):/' good
mutant refusal    's/if rc != 0 and ref is not None:/if False:/' refuse
mutant think      's/if "<\/think>" in text:/if False:/' good
mutant only-vacuity 's/if a.only and not matched:/if False:/' only-rung
mutant rungs-silent 's/^    if rc:$/    if False:/' rungs-empty
mutant declaim      's/        if d:  # the judge owes nothing here/        if False:  # the judge owes nothing here/' declaim
mutant served-name 's/"model": self.model, /"model": "apr", /' good
mutant unnamed     's/    if not S.model:/    if False:/' unnamed
mutant offmode-budget 's/target = min(tok, int(ctx) - budget - 1)/target = min(tok, int(ctx) - a.max_tokens_thinking - 1)/' offmode
mutant admit-off 's/        return None if (not self.on or verb == "serve") else/        return None if True else/' admit
mutant admit-jobs 's/        if h\["runner_jobs"\] > self.max_jobs:/        if False:/' admit
mutant admit-swap 's/        if used > self.swap_pct:/        if False:/' admit
mutant admit-mem  's/        if h\["mem_available"\] < need + self.headroom:/        if False:/' admit
mutant admit-unreadable 's/        if any(h.get(k) is None for k in/        if False and any(h.get(k) is None for k in/' admit
mutant admit-serve 's/        why = a.admit_obj.check_serve(item, .*/        why = None/' admit
mutant admit-need 's/        return None if w is None or kv is None else int(w).*/        return 0/' admit
mutant admit-unmeasured 's/        return "admission: cell need unmeasured.*/        return self.refusal(h, need or 0)/' admit

wait
n=1
while [ "$n" -le "$MUT_N" ]; do
  if [ -s "$WORK/mres.$n" ]; then
    cat "$WORK/mres.$n"
    mrc=$(cat "$WORK/mrc.$n" 2>/dev/null || true)
    if [ "$mrc" != "0" ]; then
      [ -n "$mrc" ] || echo "FAIL  mutant #$n left no exit status -- its verdict is unknown"
      bad=1
    fi
  else
    echo "FAIL  mutant #$n left no result line -- its verdict is unknown"
    bad=1
  fi
  n=$((n + 1))
done

[ "$bad" = 0 ] && { echo "check_ladder_cells_producer: all cases and mutants as expected"; exit 0; }
exit 1
