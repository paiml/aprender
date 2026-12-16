#!/usr/bin/env bash
# check_pr_milestone_and_ref.sh — PR-tier metadata gate (#8467 I-09):
# Requires every PR to have:
#   1. A non-empty milestone (`--milestone <title>`), AND
#   2. A body (`--body <file>`) carrying `Closes|Fixes|Resolves #<N>`,
#      `Refs #<N>` (for epics), or `no-issue: <non-empty reason>`.
# Discovered by `scripts/guard_tree.sh --no-cargo` (--self-test) and invoked
# live per PR in `ci/sections.yml` (`pr-light`).
# Usage:
#   bash scripts/check_pr_milestone_and_ref.sh [--self-test]
#   bash scripts/check_pr_milestone_and_ref.sh --milestone <title> --body <file>
set -euo pipefail

die() { printf 'check_pr_milestone_and_ref: error: %s\n' "$*" >&2; exit 2; }

check_pr_meta() {
    local milestone="$1" body_file="$2" body stripped no_issue_reason
    [ -f "$body_file" ] || { printf 'FAIL: body file not found: %s\n' "$body_file" >&2; return 2; }
    if [ -z "$(printf '%s' "$milestone" | tr -d '[:space:]')" ]; then
        printf 'FAIL: PR has no milestone set (set a release milestone, e.g. 0.79.0)\n'
        return 1
    fi
    body="$(cat "$body_file")"
    stripped="$(printf '%s' "$body" | tr -d '[:space:]')"
    if [ -z "$stripped" ]; then
        printf 'FAIL: empty PR body (anti-vacuity)\n'
        return 1
    fi
    if printf '%s\n' "$body" | grep -qiE '(^|[^[:alnum:]_-])(close[sd]?|fix(e[sd])?|resolve[sd]?|refs?)[[:space:]:]+#[0-9]+'; then
        printf 'PASS: milestone=%s and body carries issue reference\n' "$milestone"
        return 0
    fi
    no_issue_reason="$(printf '%s\n' "$body" | grep -iE '^[[:space:]]*no-issue:' | sed -E 's/^[[:space:]]*[Nn][Oo]-[Ii][Ss][Ss][Uu][Ee]:[[:space:]]*//' | tr -d '[:space:]' || true)"
    if [ -n "$no_issue_reason" ]; then
        printf 'PASS: milestone=%s and body carries no-issue reason\n' "$milestone"
        return 0
    fi
    printf 'FAIL: PR body lacks Closes/Fixes/Resolves #N, Refs #<epic>, or `no-issue: <reason>`\n'
    return 1
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/pr-meta-selftest.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN
    t() {
        local name="$1" want="$2" expect="$3" ms="$4" body="$5" rc=0 out
        printf '%b' "$body" > "$td/$name.md"
        out="$(check_pr_meta "$ms" "$td/$name.md" 2>&1)" || rc=$?
        [ "$rc" -eq "$want" ] || die "self-test $name: rc=$rc want $want ($out)"
        grep -qE "$expect" <<<"$out" || die "self-test $name: output '$out' missing /$expect/"
    }
    t closes_ok      0 '^PASS:' '0.79.0' 'Closes #123\n'
    t refs_epic_ok   0 '^PASS:' '0.79.0' 'Refs #8467\nkeep-open: #8467 epic\n'
    t no_issue_ok    0 '^PASS:' '0.79.0' 'no-issue: doc typo fix\n'
    t no_milestone   1 '^FAIL: PR has no milestone' '' 'Closes #123\n'
    t missing_ref    1 '^FAIL: PR body lacks' '0.79.0' 'Just a description with no issue link\n'
    t empty_no_issue 1 '^FAIL: PR body lacks' '0.79.0' 'no-issue:   \n'
    t empty_body     1 '^FAIL: empty PR body' '0.79.0' '   \n'
    printf 'check_pr_milestone_and_ref --self-test: PASS (7/7)\n'
    exit 0
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--self-test | --milestone <title> --body <file>]\n' "$0"
        exit 2
        ;;
    --self-test|"")
        self_test
        ;;
    --milestone|--body)
        MS=""
        BF=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --milestone) MS="${2:-}"; shift 2 ;;
                --body) BF="${2:-}"; shift 2 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        [ -n "$BF" ] || die "--body <file> is required"
        check_pr_meta "$MS" "$BF"
        ;;
    *)
        die "unknown argument: $1"
        ;;
esac
