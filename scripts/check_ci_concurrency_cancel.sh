#!/usr/bin/env bash
# check_ci_concurrency_cancel.sh -- which CI run a newer run cancels (#5381).
#
# THE DEFECT, measured 2026-10-15. A merge-queue entry that is kicked and then
# re-enqueued on the SAME base gets the SAME ref,
# `gh-readonly-queue/main/pr-<N>-<base oid>`. Run 38693636752 built
# `pr-5369-8f601caff2...` (06:38:37Z) and kept running after #5369's kick; the
# re-enqueue run 38694775126 carried the identical ref (06:49:44Z), landed in the
# same concurrency group `ci-${{ github.event.pull_request.number || github.ref }}`,
# and -- `cancel-in-progress` being true for `pull_request` only -- QUEUED behind
# the dead run for about 31 minutes.
#
# WHY CANCELLING IS SAFE FOR merge_group. The ref names exactly one queue entry:
# (PR number, base oid) -- see check_ci_unwedge.sh rule 3, which measured that the
# 40 hex IS the entry's baseCommit.oid. GitHub only dispatches a second run for an
# existing ref when that entry was rebuilt, so the older run on that ref is building
# a verdict nobody will read. Distinct stacked entries have distinct refs, so they
# never share a group and never cancel each other (rows M2/M3). What #3292 warned
# against -- cancelling a LIVE queue build by hand -- cannot happen through this
# expression: only a newer run in the SAME group cancels.
#
# PUSHES TO MAIN SHARE ONE GROUP. GitHub keeps one started and one waiting run per group, and a push does not
# cancel: a started run is never cut, a waiting one gives way to the newer push. A run started by hand or by the
# clock has a group of its own, a repeat of an older run too, and a tag: none shares the pushes' group or pushes one out.
#
# THE MODEL. GitHub evaluates `cancel-in-progress` on the NEW run. This guard evaluates the group expression of
# .github/workflows/ci.yml for each run of the case table below, reads which events cancel, and refuses a shape it
# cannot model. CANCELS: the started run is cut. QUEUES: same group, the started run goes on and the new one waits
# (a run already waiting there gives way). INDEPENDENT: two groups.
#
# Usage
#   bash scripts/check_ci_concurrency_cancel.sh              check ci.yml
#   bash scripts/check_ci_concurrency_cancel.sh --self-test  the table must also
#                                                            go RED on its mutants
#   bash scripts/check_ci_concurrency_cancel.sh --help
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CI_YML="${CI_YML:-$ROOT/.github/workflows/ci.yml}"
GOOD_GROUP="ci-\${{ github.event.pull_request.number || (github.event_name == 'push' && github.ref == 'refs/heads/main' && github.run_attempt == '1' && 'main') || ((github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' || github.ref == 'refs/heads/main') && github.run_id) || github.ref }}"
GOOD_CANCEL="\${{ github.event_name == 'pull_request' || github.event_name == 'merge_group' }}"
GAVE_SHA=0123456789012345678901234567890123456789

Q='refs/heads/gh-readonly-queue/main'
B1='8f601caff2eeef7224c3aa58ac3382bb3ab688f0'
B2='a95ebe9ad8b85859bc66814174eeba5b3321b125'
B3='0c6932fd543b78c46dcb18998bf974960401b7c9'

# id | old event | old PR | old ref | new event | new PR | new ref | expected
CASES="$(cat <<EOF
P1|pull_request|5369|refs/pull/5369/merge|pull_request|5369|refs/pull/5369/merge|CANCELS
P2|pull_request|5369|refs/pull/5369/merge|pull_request|5370|refs/pull/5370/merge|INDEPENDENT
M1|merge_group||$Q/pr-5369-$B1|merge_group||$Q/pr-5369-$B1|CANCELS
M2|merge_group||$Q/pr-5369-$B1|merge_group||$Q/pr-5370-$B2|INDEPENDENT
M3|merge_group||$Q/pr-5370-$B2|merge_group||$Q/pr-5371-$B3|INDEPENDENT
M4|merge_group||$Q/pr-5369-$B1|merge_group||$Q/pr-5369-$B3|INDEPENDENT
X1|pull_request|5369|refs/pull/5369/merge|merge_group||$Q/pr-5369-$B1|INDEPENDENT
X2|merge_group||$Q/pr-5369-$B1|pull_request|5369|refs/pull/5369/merge|INDEPENDENT
H1|push||refs/heads/main#$B1|push||refs/heads/main#$B2|QUEUES
H2|push||refs/heads/main#$B1|workflow_dispatch||refs/heads/main#$B1|INDEPENDENT
H3|workflow_dispatch||refs/heads/main#$B1|workflow_dispatch||refs/heads/main#$B1|INDEPENDENT
H4|push||refs/heads/main#$B1|push||refs/heads/main#$B1|QUEUES
H5|push||refs/heads/main#$B1|schedule||refs/heads/main#$B1|INDEPENDENT
H6|schedule||refs/heads/main#$B1|push||refs/heads/main#$B2|INDEPENDENT
H7|schedule||refs/heads/main#$B1|workflow_dispatch||refs/heads/main#$B1|INDEPENDENT
H8|push||refs/heads/main#$B2|push:2||refs/heads/main#$B1|INDEPENDENT
T1|push||refs/tags/v0.72.0#$B1|push||refs/tags/v0.72.0#$B1|QUEUES
T2|push||refs/tags/v0.72.0#$B1|push||refs/heads/main#$B2|INDEPENDENT
EOF
)"

usage() {
    sed -n '2,35p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# top_level_key FILE KEY -> the value of KEY inside the top-level `concurrency:` block.
top_level_key() {
    awk -v key="$2" '
        /^concurrency:[[:space:]]*$/ { inblk = 1; next }
        inblk && /^[^[:space:]#]/      { inblk = 0 }
        inblk && $1 == key ":" {
            sub("^[[:space:]]*" key ":[[:space:]]*", "")
            print
            exit
        }' "$1"
}

# cancel_events EXPR -> the events the expression is true for, one per line, or
# `ALL` for a literal `true`. rc 1 on any shape this guard cannot model.
cancel_events() {
    local expr="$1" inner term
    case "$expr" in
        true) echo ALL; return 0 ;;
        false) return 0 ;;
    esac
    [[ "$expr" =~ ^\$\{\{[[:space:]]*(.*[^[:space:]])[[:space:]]*\}\}$ ]] || return 1
    inner="${BASH_REMATCH[1]}"
    inner="${inner//||/$'\n'}"
    while IFS= read -r term; do
        [[ "$term" =~ ^[[:space:]]*github\.event_name[[:space:]]*==[[:space:]]*\'([a-z_]+)\'[[:space:]]*$ ]] || return 1
        echo "${BASH_REMATCH[1]}"
    done <<<"$inner"
}

# group EXPR EVENT PR REF#SHA RUN_ID -> the group of one run; rc 1 on a shape this cannot evaluate. GitHub's
# `a || b` is a when a is set, else b; `a && b` is b when a is set, else a.
group() {
    [[ "$1" =~ ^ci-\$\{\{\ (.*)\ \}\}$ ]] || return 1
    awk -v expr="${BASH_REMATCH[1]}" -v evt="$2" -v pr="$3" -v ref="${4%%#*}" -v sha="${4#*#}" -v run="$5" '
    function set(v) { return v != "" && v != "false" }
    function any(   v, w) { v = all(); while (t[p] == "||") { p++; w = all(); if (!set(v)) v = w } return v }
    function all(   v, w) { v = cmp(); while (t[p] == "&&") { p++; w = cmp(); if (set(v)) v = w } return v }
    function cmp(   v) { v = one(); if (t[p] == "==") { p++; v = (v == one()) ? "true" : "false" } return v }
    function one(   v, w) {
        w = t[p++]
        if (w == "(") { v = any(); if (t[p++] != ")") bad = 1; return v }
        if (w ~ /^\047[^\047]*\047$/) return substr(w, 2, length(w) - 2)
        if (w in ctx) return ctx[w]
        bad = 1; return "" }
    BEGIN {
        split(evt, e, ":"); ctx["github.run_attempt"] = e[2] == "" ? "1" : e[2] # "push:2" is a repeat by hand
        ctx["github.event_name"] = e[1]; ctx["github.event.pull_request.number"] = pr
        ctx["github.ref"] = ref; ctx["github.sha"] = sha; ctx["github.run_id"] = run
        while (match(expr, /^ *(\|\||&&|==|\(|\)|\047[^\047]*\047|[a-z_.]+) */)) {
            w = substr(expr, 1, RLENGTH); gsub(/^ +| +$/, "", w); t[++n] = w; expr = substr(expr, RLENGTH + 1) }
        p = 1; v = any()
        if (bad || expr != "" || p != n + 1) exit 1
        print "ci-" v }'
}

# replay GROUP EVENTS -> one row per case, rc 1 when any row differs from its expectation.
replay() {
    local gexpr="$1" events="$2" bad=0 id oe op oref ne np nref want got a b
    while IFS='|' read -r id oe op oref ne np nref want; do
        a=$(group "$gexpr" "$oe" "$op" "$oref" 1001) && b=$(group "$gexpr" "$ne" "$np" "$nref" 1002) \
            || { echo "  RED   cannot evaluate the concurrency group $gexpr"; return 1; }
        if [[ "$a" != "$b" ]]; then
            got=INDEPENDENT
        elif [[ "$events" == ALL ]] || grep -qxF -- "${ne%%:*}" <<<"$events"; then
            got=CANCELS
        else
            got=QUEUES
        fi
        if [[ "$got" == "$want" ]]; then
            printf '  ok    %-3s %s -> %s: %s\n' "$id" "$oe" "$ne" "$got"
        else
            printf '  RED   %-3s %s -> %s: %s, want %s\n' "$id" "$oe" "$ne" "$got" "$want"
            bad=1
        fi
    done <<<"$CASES"
    return "$bad"
}

# A run that gave way while it waited is "cancelled" with NO check run (every such run of main read on 2026-12-24
# had 0 jobs), so it adds no row to what the release check reads. release_rows <rows such a run adds>
release_rows() {
    local hand out bad=0 check="$ROOT/scripts/release/sha_checks.sh"
    hand="$GAVE_SHA\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-01-01T00:00:00Z\tworkflow_dispatch\n"
    if out=$(SHA_CHECKS_EVENT='' SHA_CHECKS_TSV=<(printf '%b' "$hand$1") bash "$check" "$GAVE_SHA" CI:workspace-test); then
        echo '  ok    G1  a green hand run stays green beside a push run that gave way'
    else echo "  RED   G1  the run that gave way turned a green hand run red: $out"; bad=1; fi
    out=$(env -u SHA_CHECKS_EVENT SHA_CHECKS_TSV=<(printf '%b' "$1") bash "$check" "$GAVE_SHA" CI:workspace-test)
    if [[ "$out" == "bad "*"no 'workspace-test' run"* ]]; then
        echo '  ok    G2  alone it is no green, and no failed test either: the check says there is no run'
    else echo "  RED   G2  a push run that gave way reads as: $out"; bad=1; fi
    return "$bad"
}

check_file() {
    local g c events rc=0
    g="$(top_level_key "$CI_YML" group)"
    c="$(top_level_key "$CI_YML" cancel-in-progress)"
    if ! events="$(cancel_events "$c")"; then
        printf 'RED: cancel-in-progress %q is not a shape this guard can model\n' "$c"
        return 1
    fi
    printf 'group: %s\ncancel-in-progress: %s\n' "$g" "$c"
    replay "$g" "$events" || rc=1
    release_rows "" || rc=1
    return "$rc"
}

# killed GROUP CANCEL -> rc 0 when the table goes RED on this mutant, and prints the rows that did.
killed() {
    local out
    if out="$(replay "$1" "$(cancel_events "$2")")"; then
        echo "  RED   the table passed the mutant: $1 / $2"
        return 1
    fi
    grep '^  RED' <<<"$out" | sed 's/RED /killed/'
}

self_test() {
    local bad=0 m
    echo "-- the table on the wanted expressions --"
    replay "$GOOD_GROUP" "$(cancel_events "$GOOD_CANCEL")" && release_rows "" || bad=1
    echo "-- mutants of cancel-in-progress must go RED --"
    for m in "\${{ github.event_name == 'pull_request' }}" true; do
        killed "$GOOD_GROUP" "$m" || bad=1
    done
    echo "-- mutants of the group must go RED: one per commit; a repeat with the pushes; hand runs with them; by ref --"
    local q="'" main pushed hand again
    main="${q}main${q}) ||" pushed="github.event_name == ${q}push${q} && "
    hand=" || ((github.event_name == ${q}schedule${q} || github.event_name == ${q}workflow_dispatch${q} || github.ref == ${q}refs/heads/main${q}) && github.run_id)"
    again="github.run_attempt == ${q}1${q} && "
    for m in "${GOOD_GROUP/"$main"/github.sha) ||}" "${GOOD_GROUP/"$pushed"/}" "${GOOD_GROUP/"$hand"/}" "${GOOD_GROUP/"$again"/}"; do
        [[ "$m" != "$GOOD_GROUP" ]] || { echo "  RED   a mutant changed nothing"; bad=1; }
        killed "$m" "$GOOD_CANCEL" || bad=1
    done
    echo "-- a gave-way run that did bring a check run must go RED --"
    if release_rows "$GAVE_SHA\tCI\tworkspace-test\tCOMPLETED\tCANCELLED\t\tpush\n" >/dev/null; then
        echo "  RED   the release rows passed it"; bad=1
    else echo "  killed G1"; fi
    echo "-- shapes it must refuse --"
    for m in "\${{ github.ref != 'refs/heads/main' }}" "\${{ github.event_name == 'pull_request' && true }}"; do
        if cancel_events "$m" >/dev/null; then echo "  RED   modelled: $m"; bad=1; else echo "  ok    refused: $m"; fi
    done
    for m in "ci-\${{ format('{0}', github.ref) }}" "ci-\${{ github.ref || }}"; do
        if group "$m" push "" refs/heads/main 1 >/dev/null; then echo "  RED   evaluated: $m"; bad=1; else echo "  ok    refused: $m"; fi
    done
    return "$bad"
}

case "${1:-}" in
    --help|-h) usage ;;
    --self-test) self_test && echo "PASS self-test" || { echo "FAIL self-test"; exit 1; } ;;
    "") check_file && echo "PASS $CI_YML" || { echo "FAIL $CI_YML"; exit 1; } ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
esac
