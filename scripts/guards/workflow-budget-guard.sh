#!/usr/bin/env bash
# workflow-budget-guard.sh -- enforce DEVOPS-001 GitHub Actions workflow budget and contracts.
#
# Enforces:
#   1. Anti-vacuity: target directory exists and has >= 1 workflow file (0 files = exit 2).
#   2. Workflow budget: at most MAX_WORKFLOWS (default 8) *.yml/*.yaml files.
#   3. Concurrency contract: every non-(workflow_call-only) workflow declares top-level
#      `concurrency.group` and `concurrency.cancel-in-progress`; workflows triggering on
#      push/schedule/release/workflow_run never set literal `cancel-in-progress: true`.
#   4. Timeouts: every job declaring `runs-on:` declares `timeout-minutes:`.
#   5. sccache: every workflow invoking cargo/fat_driver/pr_fast_cargo wires sccache.
#   6. Fork PR closer: `fork-pr-closer.yml` exists and matches its sha256 pin in
#      `.github/pull-request-target-allowlist.txt`.
#
# Usage:
#   scripts/guards/workflow-budget-guard.sh [--dir DIR] [--allowlist FILE] [--max N]
#   scripts/guards/workflow-budget-guard.sh --self-test
# Exit: 0 pass, 1 violation, 2 usage/tool/anti-vacuity error.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

WORKFLOW_DIR="$REPO_ROOT/.github/workflows"
ALLOWLIST_FILE="$REPO_ROOT/.github/pull-request-target-allowlist.txt"
MAX_WORKFLOWS=8
MODE="check"

usage() {
  cat <<'EOF'
Usage:
  workflow-budget-guard.sh [--dir DIR] [--allowlist FILE] [--max N]
  workflow-budget-guard.sh --self-test
EOF
}

check_deps() {
  command -v yq >/dev/null 2>&1 || { echo "workflow-budget-guard: yq not found" >&2; return 2; }
  command -v jq >/dev/null 2>&1 || { echo "workflow-budget-guard: jq not found" >&2; return 2; }
  command -v sha256sum >/dev/null 2>&1 || { echo "workflow-budget-guard: sha256sum not found" >&2; return 2; }
}

run_check() {
  local dir="$1" allow="$2" max_wf="$3"
  local list_file scanned=0 bad=0 f base wf_json triggers non_call_count has_protected
  local has_conc group_val cancel_val cancel_type missing_to job_runs has_sccache
  local closer_path want_hash have_hash

  check_deps || return 2
  [ -d "$dir" ] || { echo "workflow-budget-guard: no such directory: $dir" >&2; return 2; }
  case "$max_wf" in
    ''|*[!0-9]*) echo "workflow-budget-guard: --max must be a positive integer: $max_wf" >&2; return 2 ;;
  esac
  [ "$max_wf" -ge 1 ] || { echo "workflow-budget-guard: --max must be >= 1" >&2; return 2; }

  list_file="$(mktemp)"
  [ -n "$list_file" ] && [ -f "$list_file" ] || return 2
  # shellcheck disable=SC2064
  trap "rm -f '${list_file}'" RETURN

  find "$dir" -maxdepth 1 \( -type f -o -type l \) \( -name '*.yml' -o -name '*.yaml' \) -print | sort > "$list_file"

  while IFS= read -r f; do
    [ -n "$f" ] || continue
    scanned=$((scanned + 1))
    base="$(basename "$f")"

    if [ ! -f "$f" ]; then
      echo "FAIL $base: not a regular file or dangling symlink" >&2
      bad=$((bad + 1))
      continue
    fi

    if ! wf_json="$(yq -o=json '.' "$f" 2>/dev/null)"; then
      echo "FAIL $base: invalid YAML" >&2
      bad=$((bad + 1))
      continue
    fi

    # Extract normalized trigger names (handles `on` or YAML 1.1 `true` key, string/list/map).
    triggers="$(jq -r '
      (.on // .true // empty) |
      if type == "string" then [.]
      elif type == "array" then map(if type == "string" then . elif type == "object" then (keys[]) else empty end)
      elif type == "object" then keys
      else [] end | .[]
    ' <<< "$wf_json" 2>/dev/null || true)"

    non_call_count=0
    has_protected=0
    while IFS= read -r t; do
      [ -n "$t" ] || continue
      if [ "$t" != "workflow_call" ]; then
        non_call_count=$((non_call_count + 1))
      fi
      case "$t" in
        push|schedule|release|workflow_run) has_protected=1 ;;
      esac
    done <<< "$triggers"

    # Rule: concurrency required on every non-(workflow_call-only) workflow.
    if [ "$non_call_count" -gt 0 ]; then
      has_conc="$(jq -r '(.concurrency | type) == "object"' <<< "$wf_json")"
      if [ "$has_conc" != "true" ]; then
        echo "FAIL $base: missing top-level concurrency block" >&2
        bad=$((bad + 1))
      else
        group_val="$(jq -r '.concurrency.group // ""' <<< "$wf_json")"
        cancel_type="$(jq -r '.concurrency["cancel-in-progress"] | type' <<< "$wf_json")"
        cancel_val="$(jq -r 'if .concurrency["cancel-in-progress"] == null then "" else (.concurrency["cancel-in-progress"] | tostring) end' <<< "$wf_json")"
        if [ -z "$group_val" ]; then
          echo "FAIL $base: concurrency.group is empty" >&2
          bad=$((bad + 1))
        fi
        if [ "$cancel_type" = "null" ] || [ -z "$cancel_val" ]; then
          echo "FAIL $base: concurrency.cancel-in-progress is missing" >&2
          bad=$((bad + 1))
        elif [ "$has_protected" -eq 1 ] && [ "$cancel_type" = "boolean" ] && [ "$cancel_val" = "true" ]; then
          echo "FAIL $base: literal cancel-in-progress: true on push/schedule/release/workflow_run workflow" >&2
          bad=$((bad + 1))
        fi
      fi
    fi

    # Rule: every job with runs-on must set timeout-minutes.
    missing_to="$(jq -r '
      (.jobs // {}) | to_entries[] |
      select(.value | type == "object") |
      select(.value["runs-on"] != null and .value["timeout-minutes"] == null) |
      .key
    ' <<< "$wf_json" 2>/dev/null || true)"
    if [ -n "$missing_to" ]; then
      while IFS= read -r j; do
        [ -n "$j" ] || continue
        echo "FAIL $base: job '$j' has runs-on without timeout-minutes" >&2
        bad=$((bad + 1))
      done <<< "$missing_to"
    fi

    # Rule: every workflow invoking Rust build/test tooling must wire sccache.
    job_runs="$(jq -r '
      (.jobs // {}) | to_entries[] |
      select(.value | type == "object") |
      (.value.steps // [])[] |
      select(type == "object") |
      .run // empty
    ' <<< "$wf_json" 2>/dev/null || true)"
    if grep -qE '(^|[[:space:];|&`"(])(cargo[[:space:]]+(build|test|nextest|check|clippy|run|bench|llvm-cov|mutants|install)|python3[[:space:]]+scripts/ci/fat_driver\.py|bash[[:space:]]+scripts/ci/pr_fast_cargo\.sh)' <<< "$job_runs"; then
      has_sccache="$(grep -c 'sccache' "$f" || true)"
      if [ "$has_sccache" -eq 0 ]; then
        echo "FAIL $base: invokes cargo/build tooling without sccache" >&2
        bad=$((bad + 1))
      fi
    fi
  done < "$list_file"

  if [ "$scanned" -eq 0 ]; then
    echo "workflow-budget-guard: anti-vacuity failure: 0 workflow files in $dir" >&2
    return 2
  fi

  if [ "$scanned" -gt "$max_wf" ]; then
    echo "FAIL budget: $scanned workflow files exceeds max $max_wf" >&2
    bad=$((bad + 1))
  fi

  # Rule: fork-pr-closer.yml must exist and match its sha256 pin in allowlist.
  closer_path="$dir/fork-pr-closer.yml"
  if [ ! -f "$closer_path" ] || [ -L "$closer_path" ]; then
    echo "FAIL fork-pr-closer.yml: missing or not a regular file in $dir" >&2
    bad=$((bad + 1))
  else
    want_hash=""
    if [ -f "$allow" ]; then
      want_hash="$(sed -e 's/[[:space:]]*#.*$//' "$allow" | awk '$1 == "fork-pr-closer.yml" && $2 ~ /^sha256:[0-9a-f]{64}$/ { sub(/^sha256:/, "", $2); print $2; exit }')"
    fi
    if [ -z "$want_hash" ]; then
      echo "FAIL fork-pr-closer.yml: missing sha256 pin in $allow" >&2
      bad=$((bad + 1))
    else
      have_hash="$(sha256sum "$closer_path" | cut -d' ' -f1)"
      if [ "$have_hash" != "$want_hash" ]; then
        echo "FAIL fork-pr-closer.yml: sha256 mismatch (have $have_hash, pinned $want_hash)" >&2
        bad=$((bad + 1))
      fi
    fi
  fi

  echo "workflow-budget-guard: scanned $scanned workflow file(s) (budget <= $max_wf), $bad violation(s)"
  [ "$bad" -eq 0 ]
}

write_good_fixture() {
  local d="$1" al="$2" h
  mkdir -p "$d"
  cat > "$d/ci.yml" <<'YAML'
name: CI
on:
  pull_request:
  push:
    branches: [main]
concurrency:
  group: ci-${{ github.event.pull_request.number || github.ref }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}
jobs:
  build:
    runs-on: [self-hosted, Linux, X64, clean-room]
    timeout-minutes: 30
    env:
      RUSTC_WRAPPER: sccache
    steps:
      - run: cargo test --lib
YAML
  cat > "$d/fork-pr-closer.yml" <<'YAML'
name: Fork PR Closer
on:
  pull_request_target:
    types: [opened, reopened]
concurrency:
  group: fork-pr-closer-${{ github.event.pull_request.number }}
  cancel-in-progress: true
permissions: {}
jobs:
  close:
    uses: paiml/.github/.github/workflows/fork-pr-closer.yml@830147e62523b292823e3134943de10265c4569e
YAML
  h="$(sha256sum "$d/fork-pr-closer.yml" | cut -d' ' -f1)"
  printf 'fork-pr-closer.yml sha256:%s # self-test pin\n' "$h" > "$al"
}

run_self_test() {
  local tmp fail=0 rc d al i
  tmp="$(mktemp -d)"
  # shellcheck disable=SC2064
  trap "rm -rf '${tmp}'" EXIT

  assert_rc() {
    local label="$1" want="$2" dir="$3" allow="$4" max_wf="$5"
    rc=0
    run_check "$dir" "$allow" "$max_wf" >"$tmp/out.log" 2>&1 || rc=$?
    if [ "$rc" -eq "$want" ]; then
      printf '  ok    %-38s (rc=%d)\n' "$label" "$rc"
    else
      printf '  FAIL  %-38s want rc=%d got rc=%d\n' "$label" "$want" "$rc" >&2
      sed 's/^/        /' "$tmp/out.log" >&2
      fail=1
    fi
  }

  echo "=== workflow-budget-guard.sh --self-test ==="

  # 1. Known-good fixture passes.
  d="$tmp/good"; al="$tmp/good.allow"
  write_good_fixture "$d" "$al"
  assert_rc "known-good fixture passes" 0 "$d" "$al" 8

  # 2. Anti-vacuity: empty directory exits 2.
  mkdir -p "$tmp/empty"
  assert_rc "anti-vacuity empty dir -> rc 2" 2 "$tmp/empty" "$al" 8

  # 3. Budget exceeded (>8 workflows) fails.
  d="$tmp/over"; al="$tmp/over.allow"
  write_good_fixture "$d" "$al"
  for i in 1 2 3 4 5 6 7; do
    cp "$d/ci.yml" "$d/extra-$i.yml"
  done
  assert_rc "over budget (9 > 8) fails" 1 "$d" "$al" 8

  # 4. Missing top-level concurrency fails.
  d="$tmp/noconc"; al="$tmp/noconc.allow"
  write_good_fixture "$d" "$al"
  awk '/^concurrency:/{skip=1;next} skip && /^  /{next} {skip=0;print}' "$d/ci.yml" > "$d/ci.yml.new"
  mv "$d/ci.yml.new" "$d/ci.yml"
  assert_rc "missing concurrency fails" 1 "$d" "$al" 8

  # 5. Literal cancel-in-progress: true on schedule workflow fails.
  d="$tmp/schedcancel"; al="$tmp/schedcancel.allow"
  write_good_fixture "$d" "$al"
  cat > "$d/nightly.yml" <<'YAML'
name: Nightly
on:
  schedule:
    - cron: '0 3 * * *'
concurrency:
  group: nightly
  cancel-in-progress: true
jobs:
  run:
    runs-on: [self-hosted, Linux, X64, clean-room]
    timeout-minutes: 30
    steps:
      - run: echo ok
YAML
  assert_rc "cancel-in-progress: true on schedule" 1 "$d" "$al" 8

  # 6. Missing timeout-minutes on runs-on job fails.
  d="$tmp/noto"; al="$tmp/noto.allow"
  write_good_fixture "$d" "$al"
  grep -v 'timeout-minutes:' "$d/ci.yml" > "$d/ci.yml.new"
  mv "$d/ci.yml.new" "$d/ci.yml"
  assert_rc "missing timeout-minutes fails" 1 "$d" "$al" 8

  # 7. Cargo workflow without sccache fails.
  d="$tmp/noscc"; al="$tmp/noscc.allow"
  write_good_fixture "$d" "$al"
  grep -v 'sccache' "$d/ci.yml" > "$d/ci.yml.new"
  mv "$d/ci.yml.new" "$d/ci.yml"
  assert_rc "cargo workflow without sccache fails" 1 "$d" "$al" 8

  # 8. Missing fork-pr-closer.yml fails.
  d="$tmp/nocloser"; al="$tmp/nocloser.allow"
  write_good_fixture "$d" "$al"
  rm -f "$d/fork-pr-closer.yml"
  assert_rc "missing fork-pr-closer.yml fails" 1 "$d" "$al" 8

  # 9. Mismatched fork-pr-closer.yml sha256 fails.
  d="$tmp/badpin"; al="$tmp/badpin.allow"
  write_good_fixture "$d" "$al"
  printf 'fork-pr-closer.yml sha256:%s # bad\n' "0000000000000000000000000000000000000000000000000000000000000000" > "$al"
  assert_rc "mismatched fork-pr-closer pin fails" 1 "$d" "$al" 8

  # 10. workflow_call-only workflow without concurrency is allowed.
  d="$tmp/callonly"; al="$tmp/callonly.allow"
  write_good_fixture "$d" "$al"
  cat > "$d/reusable.yml" <<'YAML'
name: Reusable
on:
  workflow_call:
jobs:
  ping:
    runs-on: [self-hosted, Linux, X64, clean-room]
    timeout-minutes: 5
    steps:
      - run: echo ok
YAML
  assert_rc "workflow_call-only without concurrency" 0 "$d" "$al" 8

  # 11. Scheduled workflow with cancel-in-progress: false passes.
  d="$tmp/schedok"; al="$tmp/schedok.allow"
  write_good_fixture "$d" "$al"
  cat > "$d/nightly.yml" <<'YAML'
name: Nightly
on:
  schedule:
    - cron: '0 3 * * *'
concurrency:
  group: nightly
  cancel-in-progress: false
jobs:
  run:
    runs-on: [self-hosted, Linux, X64, clean-room]
    timeout-minutes: 30
    steps:
      - run: echo ok
YAML
  assert_rc "cancel-in-progress: false on schedule" 0 "$d" "$al" 8

  if [ "$fail" -ne 0 ]; then
    echo "SELF-TEST FAILED" >&2
    return 1
  fi
  echo "SELF-TEST PASSED"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dir)
      [ $# -ge 2 ] || { usage >&2; exit 2; }
      WORKFLOW_DIR="$2"
      shift 2
      ;;
    --allowlist)
      [ $# -ge 2 ] || { usage >&2; exit 2; }
      ALLOWLIST_FILE="$2"
      shift 2
      ;;
    --max)
      [ $# -ge 2 ] || { usage >&2; exit 2; }
      MAX_WORKFLOWS="$2"
      shift 2
      ;;
    --self-test)
      MODE="self-test"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "workflow-budget-guard: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ "$MODE" = "self-test" ]; then
  run_self_test
else
  run_check "$WORKFLOW_DIR" "$ALLOWLIST_FILE" "$MAX_WORKFLOWS"
fi
