#!/usr/bin/env bash
# check_ci_draft_skip.sh -- a draft PR does not run the full CI, and the required checks still report.
#
# THE RULE (operator, via arbiter-cop, 2026-10-21 ~13:52Z: "yes to all three", item 3). On a draft pull_request:
#   1. `on.pull_request.types` is [opened, synchronize, reopened, ready_for_review], so marking a PR ready fires the full run.
#   2. the heavy jobs x86-main and workspace-test-shard carry `github.event.pull_request.draft != true` in their `if:`.
#   3. the three verdict jobs (workspace-test, ci-gate, gate) read `DRAFT: ${{ github.event.pull_request.draft }}` and
#      exit 0 on `true`, so `workspace-test`, `ci / gate` and `gate` still REPORT (a draft cannot be queued or merged).
#   4. workspace-test's checkout / download-artifact / sigma steps are skipped on a draft (they would fail with no shards).
#   5. x86-main, determinism, workspace-test-shard and workspace-test also run on a hand start on main or release/* (#7073): the
#      full tier on one exact commit before its tag.
# No third state: nothing here is continue-on-error; a non-draft PR, a merge_group entry and a push run exactly as before.
#
# Usage:  bash scripts/check_ci_draft_skip.sh [--self-test] [WORKFLOW_FILE]
# Wired:  ci/explicit-test-commands.d/840-ci-draft-skip.cmd (--self-test) and guard_tree.sh (no args).
set -euo pipefail

# has PATTERN -> rc 0 when stdin has a matching line. It reads ALL of stdin: `grep -q` stops at the first match, the
# writer (bash prints one line per write) then dies of SIGPIPE, and under pipefail a present line reads as absent
# (main red at e5c9b77b, 2026-11-12: "verdict job ci-gate does not read the draft flag" on an unchanged workflow).
has() { /usr/bin/grep "$@" > /dev/null; }

# job_block FILE JOB -> the lines of `  JOB:` up to the next two-space-indented key
job_block() {
    awk -v j="$2" '
        $0 ~ "^  " j ":[[:space:]]*$" { on = 1; print; next }
        on && /^  [A-Za-z0-9_-]+:/ { exit }
        on { print }' "$1"
}

check() { # FILE -> prints one FAIL line per violated condition; rc 1 when any
    local f="$1" bad=0 j blk
    if ! awk '/^  pull_request:/{p=1;next} p&&/^  [a-z_]+:/{exit} p&&/types:/{print}' "$f" \
        | has 'opened.*synchronize.*reopened.*ready_for_review'; then
        echo "FAIL  on.pull_request.types lacks opened, synchronize, reopened, ready_for_review"; bad=1
    fi
    for j in x86-main workspace-test-shard; do
        blk="$(job_block "$f" "$j")"
        if [ -z "$blk" ]; then echo "FAIL  job $j not found"; bad=1; continue; fi
        if ! printf '%s\n' "$blk" | /usr/bin/grep -E '^    if:' | has 'github.event.pull_request.draft != true'; then
            echo "FAIL  job $j has no draft guard in its if:"; bad=1
        fi
    done
    for j in x86-main determinism workspace-test-shard workspace-test; do
        if ! job_block "$f" "$j" | /usr/bin/grep -E '^    if:' \
            | has -F "|| (github.event_name == 'workflow_dispatch' && (github.ref == 'refs/heads/main' || startsWith(github.ref, 'refs/heads/release/'))))"; then
            echo "FAIL  job $j does not run on a hand start on main and on release/*"; bad=1
        fi
    done
    for j in workspace-test ci-gate gate; do
        blk="$(job_block "$f" "$j")"
        if [ -z "$blk" ]; then echo "FAIL  job $j not found"; bad=1; continue; fi
        if ! printf '%s\n' "$blk" | has 'DRAFT: ${{ github.event.pull_request.draft }}'; then
            echo "FAIL  verdict job $j does not read the draft flag"; bad=1
        fi
        if ! printf '%s\n' "$blk" | has '\[ "${DRAFT:-}" != true \] || {.*exit 0'; then
            echo "FAIL  verdict job $j does not report green on a draft"; bad=1
        fi
        if printf '%s\n' "$blk" | has 'continue-on-error'; then
            echo "FAIL  verdict job $j uses continue-on-error (no third state)"; bad=1
        fi
    done
    blk="$(job_block "$f" workspace-test)"
    if [ "$(printf '%s\n' "$blk" | /usr/bin/grep -c -E 'if: [$][{][{] (needs[.]mg-reuse-wt[.]outputs[.]wt != .1. && )?github[.]event[.]pull_request[.]draft != true( && github[.]event_name != .pull_request.)? [}][}]')" -lt 3 ]; then
        echo "FAIL  workspace-test: checkout, download-artifact and sigma steps are not all skipped on a draft"; bad=1
    fi
    return "$bad"
}

self_test() {
    local src="$1" td fails=0 got name
    td="$(mktemp -d)"; trap 'rm -rf "${td:?}"' RETURN
    if got="$(check "$src")"; then echo "ok    green the workflow as committed"; else echo "FAIL  green: the workflow as committed is RED: $got"; fails=1; fi
    mutant() { # NAME SED_SCRIPT -> the mutated workflow must be RED
        name="$1"; sed -E "$2" "$src" > "$td/m.yml"
        if cmp -s "$src" "$td/m.yml"; then echo "FAIL  mutant $name changed nothing"; fails=1; return; fi
        if got="$(check "$td/m.yml")"; then echo "FAIL  mutant $name stayed GREEN"; fails=1; else echo "ok    red   mutant $name"; fi
    }
    # a long job block (past one pipe buffer, 64 KiB) must stay GREEN: the reader may not stop before the writer ends
    awk '{print} /^  ci-gate:[[:space:]]*$/{on=1} on && /DRAFT: [$]/{for(i=0;i<20000;i++) print "      # pad pad pad pad pad pad"; on=0}' "$src" > "$td/long.yml"
    if got="$(check "$td/long.yml")"; then echo "ok    green a job block longer than one pipe buffer"; else echo "FAIL  green: a long job block is RED: $got"; fails=1; fi
    mutant no-ready-for-review 's/, ready_for_review\]/]/'
    mutant x86-main-unguarded 's/ && github\.event\.pull_request\.draft != true( && github\.event_name != .pull_request.)? \}\}/ }}/'
    mutant shard-unguarded '/^  workspace-test-shard:$/,/runs-on:/{/draft != true/d;}'
    mutant gate-no-draft-exit '/echo "gate: draft PR/d'
    mutant ci-gate-no-draft-flag '/^  ci-gate:/,/^  gate:/{/DRAFT: \$/d}'
    mutant sigma-step-runs-on-draft '/Σ-executed/{n;d}'
    mutant third-state 's/^  gate:$/  gate:\n    continue-on-error: true/'
    for j in x86-main determinism workspace-test-shard workspace-test; do
        mutant "$j-no-hand-start" "/^  $j:\$/,/^    if:/s# \|\| \(github\.event_name == 'workflow_dispatch' && \(github\.ref == 'refs/heads/main' \|\| startsWith\(github\.ref, 'refs/heads/release/'\)\)\)##"
        mutant "$j-hand-start-main-only" "/^  $j:\$/,/^    if:/s#\(github\.ref == 'refs/heads/main' \|\| startsWith\(github\.ref, 'refs/heads/release/'\)\)#github.ref == 'refs/heads/main'#"
    done
    return "$fails"
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1  # script-relative: no repo query, so a dubious-ownership checkout (clean-room container) cannot fail it (PMAT-6479)
case "${1:-}" in
    --self-test) self_test "${2:-$root/.github/workflows/ci.yml}"; exit $? ;;
    *)
        out="$(check "${1:-$root/.github/workflows/ci.yml}")" && { echo "ok    drafts skip the heavy jobs and the required checks still report"; exit 0; }
        printf '%s\n' "$out"; exit 1 ;;
esac
