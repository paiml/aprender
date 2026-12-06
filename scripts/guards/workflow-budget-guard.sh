#!/usr/bin/env bash
# workflow-budget-guard.sh -- enforce DEVOPS-001 GitHub Actions workflow budget and contracts.
#
# Pure POSIX awk + shell + sha256sum (zero third-party tooling: no yq, no jq, no Python).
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
MODE='check'

usage() {
  cat <<'EOF'
Usage:
  workflow-budget-guard.sh [--dir DIR] [--allowlist FILE] [--max N]
  workflow-budget-guard.sh --self-test
EOF
}

check_deps() {
  if ! command -v awk >/dev/null 2>&1; then
    echo "workflow-budget-guard: awk not found" >&2
    return 2
  fi
  if ! command -v sha256sum >/dev/null 2>&1; then
    echo "workflow-budget-guard: sha256sum not found" >&2
    return 2
  fi
}

# Parse and validate one GitHub Actions workflow file using pure POSIX awk.
# Prints FAIL lines to stderr and exits 1 if any contract violation or YAML syntax error is found.
check_workflow_file() {
  local wf_path="$1" wf_base="$2"
  awk -v base="$wf_base" '
    function ltrim(s) {
      sub(/^[ \t]+/, "", s)
      return s
    }
    function rtrim(s) {
      sub(/[ \t]+$/, "", s)
      return s
    }
    function trim(s) {
      return rtrim(ltrim(s))
    }
    function unquote(s,    n, first, last) {
      s = trim(s)
      n = length(s)
      if (n >= 2) {
        first = substr(s, 1, 1)
        last = substr(s, n, 1)
        if ((first == "\"" && last == "\"") || (first == "'"'"'" && last == "'"'"'")) {
          return substr(s, 2, n - 2)
        }
      }
      return s
    }
    function strip_comment(s,    i, n, c, q, prev_sp) {
      q = ""
      prev_sp = 1
      n = length(s)
      for (i = 1; i <= n; i++) {
        c = substr(s, i, 1)
        if (q != "") {
          if (q == "\"" && c == "\\") {
            i++
            continue
          }
          if (c == q) {
            q = ""
          }
          prev_sp = 0
        } else {
          if (c == "\"" || c == "'"'"'") {
            q = c
            prev_sp = 0
          } else if (c == "#" && prev_sp) {
            return substr(s, 1, i - 1)
          } else {
            prev_sp = (c == " " || c == "\t")
          }
        }
      }
      return s
    }
    function count_spaces(s,    i, n) {
      n = length(s)
      for (i = 1; i <= n; i++) {
        if (substr(s, i, 1) != " ") {
          return i - 1
        }
      }
      return n
    }
    function record_trigger(t) {
      t = unquote(t)
      if (t == "") {
        return
      }
      if (t != "workflow_call") {
        non_call_count++
      }
      if (t == "push" || t == "schedule" || t == "release" || t == "workflow_run") {
        has_protected = 1
      }
    }
    function check_cargo_cmd(s) {
      if (s ~ /^[ \t]*#/) {
        return
      }
      if (s ~ /(^|[ \t;|&"(\140])(cargo[ \t]+(build|test|nextest|check|clippy|run|bench|llvm-cov|mutants|install)|python3[ \t]+scripts\/ci\/fat_driver\.py|bash[ \t]+scripts\/ci\/pr_fast_cargo\.sh)([ \t;|&")'\''\140]|$)/) {
        uses_cargo = 1
      }
    }
    function check_sccache_text(s) {
      if (s ~ /^[ \t]*#/) {
        return
      }
      if (s ~ /sccache/) {
        has_sccache = 1
      }
    }
    function finish_job() {
      if (cur_job != "" && job_has_runs_on && !job_has_timeout) {
        printf "FAIL %s: job '\''%s'\'' has runs-on without timeout-minutes\n", base, cur_job > "/dev/stderr"
        bad++
      }
    }
    BEGIN {
      bad = 0
      yaml_err = 0
      in_bs = 0
      bs_indent = -1
      bs_is_run = 0
      section = ""
      has_on = 0
      has_jobs = 0
      has_conc = 0
      conc_group = ""
      conc_cancel_set = 0
      conc_cancel_raw = ""
      non_call_count = 0
      has_protected = 0
      on_child_indent = -1
      job_indent = -1
      job_prop_indent = -1
      cur_job = ""
      job_has_runs_on = 0
      job_has_timeout = 0
      uses_cargo = 0
      has_sccache = 0
    }
    {
      raw = $0
      sub(/\r$/, "", raw)

      if (in_bs) {
        if (raw ~ /^[ \t]*$/) {
          next
        }
        ind = count_spaces(raw)
        if (ind > bs_indent) {
          if (bs_is_run) {
            check_cargo_cmd(raw)
          }
          check_sccache_text(raw)
          next
        }
        in_bs = 0
        bs_indent = -1
        bs_is_run = 0
      }

      if (raw ~ /^[ \t]*$/ || raw ~ /^[ \t]*#/) {
        next
      }
      if (raw ~ /^---([ \t]*#.*|[ \t]*)$/ || raw ~ /^\.\.\.([ \t]*#.*|[ \t]*)$/) {
        next
      }

      # Reject leading tab indentation on YAML structure lines.
      if (raw ~ /^ *\t/) {
        printf "FAIL %s: invalid YAML (tab indentation on line %d)\n", base, NR > "/dev/stderr"
        yaml_err = 1
        bad++
        next
      }

      code = strip_comment(raw)
      if (trim(code) == "") {
        next
      }
      check_sccache_text(code)

      ind = count_spaces(code)
      rest = substr(code, ind + 1)

      if (ind == 0) {
        if (section == "jobs") {
          finish_job()
          cur_job = ""
          job_has_runs_on = 0
          job_has_timeout = 0
        }
        colon = index(rest, ":")
        if (colon == 0) {
          printf "FAIL %s: invalid YAML (top-level line %d missing colon)\n", base, NR > "/dev/stderr"
          yaml_err = 1
          bad++
          next
        }
        key = unquote(substr(rest, 1, colon - 1))
        val = trim(substr(rest, colon + 1))
        section = key

        if (key == "on" || key == "true") {
          has_on = 1
          on_child_indent = -1
          if (val != "") {
            if (val ~ /^\[.*\]$/) {
              inner = substr(val, 2, length(val) - 2)
              cnt = split(inner, parts, ",")
              for (i = 1; i <= cnt; i++) {
                record_trigger(parts[i])
              }
            } else {
              record_trigger(val)
            }
          }
        } else if (key == "concurrency") {
          has_conc = 1
          if (val ~ /^\{.*\}$/) {
            inner = substr(val, 2, length(val) - 2)
            cnt = split(inner, parts, ",")
            for (i = 1; i <= cnt; i++) {
              p = trim(parts[i])
              c2 = index(p, ":")
              if (c2 > 0) {
                ck = unquote(substr(p, 1, c2 - 1))
                cv = trim(substr(p, c2 + 1))
                if (ck == "group") {
                  conc_group = unquote(cv)
                } else if (ck == "cancel-in-progress") {
                  conc_cancel_raw = cv
                  conc_cancel_set = 1
                }
              }
            }
          } else if (val != "") {
            conc_group = unquote(val)
          }
        } else if (key == "jobs") {
          has_jobs = 1
          job_indent = -1
          job_prop_indent = -1
          cur_job = ""
          job_has_runs_on = 0
          job_has_timeout = 0
        }

        if (val ~ /^[|>][-+]?[0-9]*$/) {
          in_bs = 1
          bs_indent = 0
          bs_is_run = 0
        }
        next
      }

      if (section == "on" || section == "true") {
        if (on_child_indent < 0) {
          on_child_indent = ind
        }
        if (ind == on_child_indent) {
          if (rest ~ /^-[ \t]+/) {
            item = trim(substr(rest, 2))
            c2 = index(item, ":")
            if (c2 > 0) {
              record_trigger(substr(item, 1, c2 - 1))
            } else {
              record_trigger(item)
            }
          } else {
            c2 = index(rest, ":")
            if (c2 > 0) {
              record_trigger(substr(rest, 1, c2 - 1))
            }
          }
        }
        c_bs = index(rest, ":")
        if (c_bs > 0 && trim(substr(rest, c_bs + 1)) ~ /^[|>][-+]?[0-9]*$/) {
          in_bs = 1
          bs_indent = ind
          bs_is_run = 0
        }
        next
      }

      if (section == "concurrency") {
        c2 = index(rest, ":")
        if (c2 > 0) {
          ck = unquote(substr(rest, 1, c2 - 1))
          cv = trim(substr(rest, c2 + 1))
          if (ck == "group") {
            conc_group = unquote(cv)
          } else if (ck == "cancel-in-progress") {
            conc_cancel_raw = cv
            conc_cancel_set = 1
          }
          if (cv ~ /^[|>][-+]?[0-9]*$/) {
            in_bs = 1
            bs_indent = ind
            bs_is_run = 0
          }
        }
        next
      }

      if (section == "jobs") {
        if (job_indent < 0) {
          job_indent = ind
        }
        if (ind == job_indent) {
          finish_job()
          c2 = index(rest, ":")
          if (c2 > 0) {
            cur_job = unquote(substr(rest, 1, c2 - 1))
          } else {
            cur_job = ""
          }
          job_has_runs_on = 0
          job_has_timeout = 0
          job_prop_indent = -1
          next
        }
        if (ind > job_indent) {
          if (job_prop_indent < 0) {
            job_prop_indent = ind
          }
          if (ind == job_prop_indent) {
            c2 = index(rest, ":")
            if (c2 > 0) {
              jk = unquote(substr(rest, 1, c2 - 1))
              jv = trim(substr(rest, c2 + 1))
              if (jk == "runs-on") {
                job_has_runs_on = 1
              } else if (jk == "timeout-minutes" && jv != "") {
                job_has_timeout = 1
              }
              if (jv ~ /^[|>][-+]?[0-9]*$/) {
                in_bs = 1
                bs_indent = ind
                bs_is_run = 0
              }
            }
            next
          }
          # Inside job steps/nested keys: detect run: commands and block scalars.
          if (rest ~ /^(-[ \t]+)?run[ \t]*:/) {
            c2 = index(rest, ":")
            rv = trim(substr(rest, c2 + 1))
            if (rv ~ /^[|>][-+]?[0-9]*$/) {
              in_bs = 1
              bs_indent = ind
              bs_is_run = 1
            } else if (rv != "") {
              check_cargo_cmd(rv)
            }
            next
          }
          c_bs = index(rest, ":")
          if (c_bs > 0 && trim(substr(rest, c_bs + 1)) ~ /^[|>][-+]?[0-9]*$/) {
            in_bs = 1
            bs_indent = ind
            bs_is_run = 0
          }
        }
        next
      }

      c_bs = index(rest, ":")
      if (c_bs > 0 && trim(substr(rest, c_bs + 1)) ~ /^[|>][-+]?[0-9]*$/) {
        in_bs = 1
        bs_indent = ind
        bs_is_run = 0
      }
    }
    END {
      if (section == "jobs") {
        finish_job()
      }
      if (!yaml_err && (!has_on || !has_jobs)) {
        printf "FAIL %s: invalid YAML (missing top-level on: or jobs:)\n", base > "/dev/stderr"
        bad++
      }
      if (!yaml_err && has_on && non_call_count > 0) {
        if (!has_conc) {
          printf "FAIL %s: missing top-level concurrency block\n", base > "/dev/stderr"
          bad++
        } else {
          if (conc_group == "") {
            printf "FAIL %s: concurrency.group is empty\n", base > "/dev/stderr"
            bad++
          }
          if (!conc_cancel_set || conc_cancel_raw == "") {
            printf "FAIL %s: concurrency.cancel-in-progress is missing\n", base > "/dev/stderr"
            bad++
          } else if (has_protected && conc_cancel_raw ~ /^(true|True|TRUE)$/) {
            printf "FAIL %s: literal cancel-in-progress: true on push/schedule/release/workflow_run workflow\n", base > "/dev/stderr"
            bad++
          }
        }
      }
      if (uses_cargo && !has_sccache) {
        printf "FAIL %s: invokes cargo/build tooling without sccache\n", base > "/dev/stderr"
        bad++
      }
      exit (bad > 0 ? 1 : 0)
    }
  ' "$wf_path"
}

run_check() {
  local dir="$1" allow="$2" max_wf="$3"
  local list_file scanned=0 bad=0 f base closer_path want_hash have_hash

  check_deps || return 2
  if [ ! -d "$dir" ]; then
    echo "workflow-budget-guard: no such directory: $dir" >&2
    return 2
  fi
  case "$max_wf" in
    ''|*[!0-9]*)
      echo "workflow-budget-guard: --max must be a positive integer: $max_wf" >&2
      return 2
      ;;
  esac
  if [ "$max_wf" -lt 1 ]; then
    echo "workflow-budget-guard: --max must be >= 1" >&2
    return 2
  fi

  list_file="$(mktemp)"
  if [ -z "$list_file" ] || [ ! -f "$list_file" ]; then
    return 2
  fi
  # shellcheck disable=SC2064
  trap "rm -f '${list_file}'" RETURN

  find "$dir" -maxdepth 1 \( -type f -o -type l \) \( -name '*.yml' -o -name '*.yaml' \) -print | sort > "$list_file"

  while IFS= read -r f; do
    [ -n "$f" ] || continue
    scanned=$((scanned + 1))
    base="${f##*/}"

    if [ ! -f "$f" ]; then
      echo "FAIL $base: not a regular file or dangling symlink" >&2
      bad=$((bad + 1))
      continue
    fi

    if ! check_workflow_file "$f" "$base"; then
      bad=$((bad + 1))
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
    want_hash=''
    if [ -f "$allow" ]; then
      want_hash="$(sed -e 's/[[:space:]]*#.*$//' "$allow" | awk '$1 == "fork-pr-closer.yml" && $2 ~ /^sha256:[0-9a-f]{64}$/ { sub(/^sha256:/, "", $2); print $2; exit }')"
    fi
    if [ -z "$want_hash" ]; then
      echo "FAIL fork-pr-closer.yml: missing sha256 pin in $allow" >&2
      bad=$((bad + 1))
    else
      have_hash="$(sha256sum "$closer_path" | cut -d' ' -f1)"
      if [[ "$have_hash" != "$want_hash" ]]; then
        echo "FAIL fork-pr-closer.yml: sha256 mismatch (have $have_hash, pinned $want_hash)" >&2
        bad=$((bad + 1))
      fi
    fi
  fi

  printf 'workflow-budget-guard: scanned %d workflow file(s) (budget <= %d), %d violation(s)\n' "$scanned" "$max_wf" "$bad"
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
      printf '  ok    %-42s (rc=%d)\n' "$label" "$rc"
    else
      printf '  FAIL  %-42s want rc=%d got rc=%d\n' "$label" "$want" "$rc" >&2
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

  # 12. Flow-sequence trigger on: [push, pull_request] with cancel-in-progress: true fails.
  d="$tmp/flowon"; al="$tmp/flowon.allow"
  write_good_fixture "$d" "$al"
  cat > "$d/flow.yml" <<'YAML'
name: Flow
on: [push, pull_request]
concurrency:
  group: flow
  cancel-in-progress: true
jobs:
  run:
    runs-on: [self-hosted, Linux, X64, clean-room]
    timeout-minutes: 10
    steps:
      - run: echo ok
YAML
  assert_rc "flow on: [push, pr] + cancel: true fails" 1 "$d" "$al" 8

  # 13. Commented-out sccache does not satisfy sccache requirement.
  d="$tmp/cmtscc"; al="$tmp/cmtscc.allow"
  write_good_fixture "$d" "$al"
  sed 's/RUSTC_WRAPPER: sccache/# RUSTC_WRAPPER: sccache/' "$d/ci.yml" > "$d/ci.yml.new"
  mv "$d/ci.yml.new" "$d/ci.yml"
  assert_rc "commented-out sccache fails" 1 "$d" "$al" 8

  # 14. Invalid YAML (tab indentation) fails closed.
  d="$tmp/badyaml"; al="$tmp/badyaml.allow"
  write_good_fixture "$d" "$al"
  printf 'name: Bad\non:\n\tpush:\njobs:\n  a:\n    runs-on: x\n    timeout-minutes: 5\n' > "$d/bad.yml"
  assert_rc "tab-indented invalid YAML fails closed" 1 "$d" "$al" 8

  if [ "$fail" -ne 0 ]; then
    echo "SELF-TEST FAILED" >&2
    return 1
  fi
  echo "SELF-TEST PASSED"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dir)
      if [ $# -lt 2 ]; then
        usage >&2
        exit 2
      fi
      WORKFLOW_DIR="$2"
      shift 2
      ;;
    --allowlist)
      if [ $# -lt 2 ]; then
        usage >&2
        exit 2
      fi
      ALLOWLIST_FILE="$2"
      shift 2
      ;;
    --max)
      if [ $# -lt 2 ]; then
        usage >&2
        exit 2
      fi
      MAX_WORKFLOWS="$2"
      shift 2
      ;;
    --self-test)
      MODE='self-test'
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

if [[ "$MODE" == 'self-test' ]]; then
  run_self_test
else
  run_check "$WORKFLOW_DIR" "$ALLOWLIST_FILE" "$MAX_WORKFLOWS"
fi
