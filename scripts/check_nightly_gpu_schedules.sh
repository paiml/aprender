#!/usr/bin/env bash
# Verifies that `.github/workflows/nightly-gpu.yml` has:
#   1. Bijection between `on.schedule` `- cron:` strings and `github.event.schedule == '...'` job guards
#      (prevents a cron edit from silently disabling a nightly job).
#   2. No unguarded `inputs.*` expressions inside scheduled `falsifiers` / `ada-yoga` job steps
#      (scheduled runs carry no `workflow_dispatch` inputs).
# Usage:
#   scripts/check_nightly_gpu_schedules.sh [--self-test] [workflow-path]
set -euo pipefail

TMPDIR_WORK=$(mktemp -d "${TMPDIR:-/tmp}/nightly-gpu-sched.XXXXXX")
cleanup() {
  if [ -n "${TMPDIR_WORK:-}" ] && [ "$TMPDIR_WORK" != "/" ] && [ -d "$TMPDIR_WORK" ]; then
    rm -rf "${TMPDIR_WORK:?}"
  fi
}
trap cleanup EXIT

check_workflow() {
  wf="$1"
  if [ ! -f "$wf" ]; then
    echo "FAIL: workflow file missing: $wf" >&2
    return 1
  fi

  crons_file="$2"
  guards_file="$3"
  bad_file="$4"

  awk '
    /^  schedule:[[:space:]]*$/ { in_sched=1; next }
    in_sched && /^  [a-zA-Z0-9_-]+:/ { in_sched=0 }
    in_sched && /- cron:[[:space:]]*/ {
      line=$0
      sub(/^.*- cron:[[:space:]]*["'\'']/, "", line)
      sub(/["'\''].*$/, "", line)
      if (length(line) > 0) print line
    }
  ' "$wf" > "$crons_file"
  sort -u -o "$crons_file" "$crons_file"

  awk '
    /github\.event\.schedule[[:space:]]*==[[:space:]]*'\''/ {
      line=$0
      q=sprintf("%c", 39)
      pat="github\\.event\\.schedule[[:space:]]*==[[:space:]]*" q "[^" q "]+" q
      while (match(line, pat)) {
        s=substr(line, RSTART, RLENGTH)
        sub("^[^" q "]*" q, "", s)
        sub(q ".*$", "", s)
        if (length(s) > 0) print s
        line=substr(line, RSTART + RLENGTH)
      }
    }
  ' "$wf" > "$guards_file"
  sort -u -o "$guards_file" "$guards_file"

  if [ ! -s "$crons_file" ]; then
    echo "FAIL: anti-vacuity — zero cron entries found in $wf" >&2
    return 1
  fi
  if [ ! -s "$guards_file" ]; then
    echo "FAIL: anti-vacuity — zero github.event.schedule guards found in $wf" >&2
    return 1
  fi

  rc=0
  while IFS= read -r c; do
    if ! grep -Fxq -- "$c" "$guards_file"; then
      echo "FAIL: on.schedule cron '$c' has no matching job github.event.schedule guard in $wf" >&2
      rc=1
    fi
  done < "$crons_file"

  while IFS= read -r c; do
    if ! grep -Fxq -- "$c" "$crons_file"; then
      echo "FAIL: job guard github.event.schedule == '$c' has no matching on.schedule cron in $wf" >&2
      rc=1
    fi
  done < "$guards_file"

  awk '
    /^  [a-zA-Z0-9_-]+:[[:space:]]*$/ {
      job=$1
      sub(/:$/, "", job)
      in_steps=0
      next
    }
    /^    steps:[[:space:]]*$/ { in_steps=1; next }
    in_steps && (job == "falsifiers" || job == "ada-yoga") {
      if ($0 ~ /\$\{\{[^}]*inputs\.[a-zA-Z0-9_-]+[^}]*\}\}/) {
        if ($0 !~ /\|\|/) {
          printf "%s:%d:%s\n", job, NR, $0
        }
      }
    }
  ' "$wf" > "$bad_file"

  if [ -s "$bad_file" ]; then
    echo "FAIL: unguarded inputs.* expression inside scheduled cuda job step(s):" >&2
    cat "$bad_file" >&2
    rc=1
  fi

  if [ "$rc" -eq 0 ]; then
    n_crons=0
    while IFS= read -r _; do
      n_crons=$((n_crons + 1))
    done < "$crons_file"
    echo "OK: $wf — $n_crons on.schedule cron(s) match job guards 1:1 and 0 unguarded inputs.* in falsifiers/ada-yoga steps"
  fi
  return "$rc"
}

run_check() {
  check_workflow "$1" "$TMPDIR_WORK/crons" "$TMPDIR_WORK/guards" "$TMPDIR_WORK/bad"
}

run_self_test() {
  cat > "$TMPDIR_WORK/good.yml" <<'EOF'
on:
  schedule:
    - cron: "30 20 * * *"
jobs:
  falsifiers:
    if: ${{ (github.event_name == 'schedule' && github.event.schedule == '30 20 * * *') || inputs.lane == 'cuda' }}
    steps:
      - run: echo "${{ github.event.inputs.silicon || 'all' }}"
EOF
  if ! run_check "$TMPDIR_WORK/good.yml" >/dev/null; then
    echo "SELF-TEST FAIL: good fixture rejected" >&2
    return 1
  fi

  cat > "$TMPDIR_WORK/drift.yml" <<'EOF'
on:
  schedule:
    - cron: "0 20 * * *"
jobs:
  falsifiers:
    if: ${{ github.event_name == 'schedule' && github.event.schedule == '30 20 * * *' }}
    steps:
      - run: echo ok
EOF
  if run_check "$TMPDIR_WORK/drift.yml" >/dev/null 2>&1; then
    echo "SELF-TEST FAIL: drifted cron was not rejected" >&2
    return 1
  fi

  cat > "$TMPDIR_WORK/unguarded-input.yml" <<'EOF'
on:
  schedule:
    - cron: "30 20 * * *"
jobs:
  falsifiers:
    if: ${{ github.event_name == 'schedule' && github.event.schedule == '30 20 * * *' }}
    steps:
      - run: echo "${{ inputs.timeout }}"
EOF
  if run_check "$TMPDIR_WORK/unguarded-input.yml" >/dev/null 2>&1; then
    echo "SELF-TEST FAIL: unguarded inputs.* was not rejected" >&2
    return 1
  fi

  cat > "$TMPDIR_WORK/empty.yml" <<'EOF'
on:
  workflow_dispatch:
jobs:
  falsifiers:
    steps:
      - run: echo ok
EOF
  if run_check "$TMPDIR_WORK/empty.yml" >/dev/null 2>&1; then
    echo "SELF-TEST FAIL: empty schedule was not rejected" >&2
    return 1
  fi

  echo "OK: check_nightly_gpu_schedules.sh --self-test passed (4/4 cases)"
}

if [[ "${1:-}" == "--self-test" ]]; then
  run_self_test
  shift || true
  if [ "$#" -gt 0 ]; then
    run_check "$1"
  fi
  exit 0
fi

run_check "${1:-.github/workflows/nightly-gpu.yml}"
