#!/usr/bin/env bash
# nightly_gpu_b2_call_test.sh -- case table for nightly-gpu.yml job b2-gpu's `if:` condition.
# Usage: bash scripts/tests/nightly_gpu_b2_call_test.sh [--self-test]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WF="${NIGHTLY_GPU_WF:-$ROOT/.github/workflows/nightly-gpu.yml}"

extract_b2_if() {
    awk '
        /^  b2-gpu:$/ { j = 1; next }
        j && /^  [a-zA-Z0-9_-]+:$/ { exit }
        j && /^    if:/ { sub(/^    if:[[:space:]]*/, ""); print; ok = 1; exit }
        END { if (!ok) exit 1 }
    ' "$1"
}

extract_other_dispatch_lanes() {
    awk '
        /^  workflow_dispatch:$/ { wd = 1; next }
        wd && /^  [a-zA-Z0-9_-]+:$/ { exit }
        wd && /^      lane:$/ { ln = 1; next }
        ln && /^      [a-zA-Z0-9_-]+:$/ { exit }
        ln && /^        options:$/ { op = 1; next }
        op && /^          - / { sub(/^          - /, ""); if ($0 != "b2-gpu") print; ok = 1; next }
        op && !/^          - / { exit }
        END { if (!ok) exit 1 }
    ' "$1"
}

judge_b2_if() {
    local expr="$1" ev="$2" ref="$3" lane="$4" list_json=""
    if [ "$ev" = "workflow_dispatch" ] && [ "$lane" = "b2-gpu" ]; then
        case "$expr" in
            *"(github.event_name == 'workflow_dispatch' && inputs.lane == 'b2-gpu')"*) printf 'run\n'; return 0 ;;
        esac
    fi
    case "$expr" in
        "(inputs.ref != '' && !contains(fromJSON('"*"'), format('{0}', inputs.lane))) || (github.event_name == 'workflow_dispatch' && inputs.lane == 'b2-gpu')")
            list_json="${expr#*(fromJSON(\'}"
            list_json="${list_json%%\'), format*}"
            if [ -n "$ref" ]; then
                case "$list_json" in *"\"${lane}\""*) printf 'skip\n' ;; *) printf 'run\n' ;; esac
            else
                printf 'skip\n'
            fi
            ;;
        "(inputs.ref != '' && inputs.lane == '') || (github.event_name == 'workflow_dispatch' && inputs.lane == 'b2-gpu')")
            if [ -n "$ref" ] && [ -z "$lane" ]; then printf 'run\n'; else printf 'skip\n'; fi
            ;;
        *) printf 'error: unrecognized b2-gpu if expression: %s\n' "$expr" >&2; return 2 ;;
    esac
}

run_case_table() {
    local wf="$1" expr="$2" fail=0 count=0 lane got other_lanes list_json
    local sha="0123456789abcdef0123456789abcdef01234567"
    other_lanes="$(extract_other_dispatch_lanes "$wf")"
    [ -n "$other_lanes" ] || { printf 'FAIL: zero non-b2-gpu dispatch lanes in %s\n' "$wf" >&2; return 1; }

    case "$expr" in
        *"fromJSON('"*"')"*)
            list_json="${expr#*fromJSON(\'}"
            list_json="${list_json%%\')*}"
            while IFS= read -r lane; do
                [ -n "$lane" ] || continue
                count=$((count + 1))
                case "$list_json" in *"\"$lane\""*) ;; *) printf 'FAIL: missing lane %s\n' "$lane" >&2; fail=$((fail + 1)) ;; esac
            done <<< "$other_lanes"
            ;;
    esac

    check_case() {
        local name="$1" ev="$2" ref="$3" ln="$4" want="$5"
        count=$((count + 1))
        if ! got="$(judge_b2_if "$expr" "$ev" "$ref" "$ln")"; then
            printf 'FAIL: %s (parse error)\n' "$name" >&2; fail=$((fail + 1)); return 0
        fi
        if [ "$got" != "$want" ]; then
            printf 'FAIL: %s: got=%s want=%s (ev=%s lane=%s)\n' "$name" "$got" "$want" "$ev" "$ln" >&2
            fail=$((fail + 1))
        fi
    }

    check_case "workflow_call_schedule" "schedule" "$sha" "" "run"
    check_case "workflow_call_release_rehearsal" "workflow_dispatch" "$sha" "release-rehearsal" "run"
    check_case "workflow_call_release_lanes" "workflow_dispatch" "$sha" "release-lanes" "run"
    check_case "direct_dispatch_b2_gpu" "workflow_dispatch" "$sha" "b2-gpu" "run"
    check_case "direct_dispatch_b2_gpu_empty_ref" "workflow_dispatch" "" "b2-gpu" "run"
    while IFS= read -r lane; do
        [ -n "$lane" ] || continue
        check_case "direct_dispatch_other_${lane}" "workflow_dispatch" "$sha" "$lane" "skip"
    done <<< "$other_lanes"
    check_case "direct_schedule" "schedule" "" "" "skip"
    check_case "direct_workflow_run" "workflow_run" "" "" "skip"

    [ "$count" -ge 10 ] || { printf 'FAIL: anti-vacuity: only %s checks ran\n' "$count" >&2; return 1; }
    [ "$fail" -eq 0 ] || { printf 'FAILED: %s of %s checks failed\n' "$fail" "$count" >&2; return 1; }
    printf 'OK: %s checks passed\n' "$count"
}

self_test() {
    local legacy="(inputs.ref != '' && inputs.lane == '') || (github.event_name == 'workflow_dispatch' && inputs.lane == 'b2-gpu')"
    local partial="(inputs.ref != '' && !contains(fromJSON('[\"cuda\"]'), format('{0}', inputs.lane))) || (github.event_name == 'workflow_dispatch' && inputs.lane == 'b2-gpu')"
    ! run_case_table "$WF" "$legacy" >/dev/null 2>&1 || { printf 'SELF-TEST FAIL: legacy passed\n' >&2; return 1; }
    ! run_case_table "$WF" "$partial" >/dev/null 2>&1 || { printf 'SELF-TEST FAIL: partial list passed\n' >&2; return 1; }
    ! judge_b2_if "true" "schedule" "abc" "" >/dev/null 2>&1 || { printf 'SELF-TEST FAIL: unknown expr not rejected\n' >&2; return 1; }
    printf 'SELF-TEST OK: 3 negative controls rejected\n'
}

[ -f "$WF" ] || { printf 'FAIL: workflow not found: %s\n' "$WF" >&2; exit 1; }
if [ "${1:-}" = "--self-test" ]; then self_test; fi
run_case_table "$WF" "$(extract_b2_if "$WF")"
