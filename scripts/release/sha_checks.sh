#!/usr/bin/env bash
# sha_checks.sh -- are the named CI checks green for exactly this commit? (#4672, C316 2c)
#
#   bash scripts/release/sha_checks.sh SHA SPEC [SPEC...]   # one verdict line per SPEC
#   bash scripts/release/sha_checks.sh --self-test          # planted rows must stay red
#
# WHY. `dogfood --phase pre-publish` re-ran fmt and the test suite on the release commit, work CI
# had already done for that same commit: the release commit reaches main through the merge queue,
# so `ci / gate` and `workspace-test` have already run on it. This script reads those results
# instead of re-measuring them. It reads; it never re-runs and never waits. Alternatives (below)
# serve any caller that accepts one of several checks.
#
# SPEC  "<workflow>:<check name>", e.g. "CI:ci / gate". Alternatives joined by "|" are
#       satisfied by any one of them: "CI:ci / coverage|Coverage Nightly:coverage".
#
# THE RULE. A SPEC is green only when its newest check run (by start time) ON THIS SHA,
# in a run of the named workflow, completed with conclusion SUCCESS. Everything else is red,
# never a skip: a red or cancelled newest run, a run still in progress, no run at all, a
# green run on a DIFFERENT commit, and a GitHub read that failed (not measured is red).
#
# GH-1: one GraphQL call per invocation, however many SPECs.
# ENV  GH (default gh) · SHA_CHECKS_REPO (paiml/aprender) · SHA_CHECKS_TSV (a file of rows to
#      judge instead of asking GitHub; the self-test plants rows through it).
# OUT  per SPEC: "ok <spec> <detail>" or "bad <spec> <why>".
# EXIT 0 every SPEC green · 1 any SPEC red, or the read failed · 2 usage.
set -uo pipefail
GH=${GH:-gh}
REPO=${SHA_CHECKS_REPO:-paiml/aprender}

# fetch SHA -> TSV rows "<sha>\t<workflow>\t<check>\t<status>\t<conclusion>\t<startedAt>\t<event>".
fetch() {
    local q='query($o:String!,$n:String!,$s:GitObjectID!){repository(owner:$o,name:$n){object(oid:$s){... on Commit{oid checkSuites(first:100){nodes{workflowRun{event workflow{name}} checkRuns(first:100){nodes{name status conclusion startedAt}}}}}}}}'
    "$GH" api graphql -f query="$q" -f o="${REPO%%/*}" -f n="${REPO#*/}" -f s="$1" \
        --jq '.data.repository.object as $c | $c.checkSuites.nodes[] | select(.workflowRun)
              | .workflowRun.workflow.name as $w | (.workflowRun.event // "") as $e | .checkRuns.nodes[]
              | [$c.oid, $w, .name, .status, (.conclusion // ""), (.startedAt // ""), $e] | @tsv'
}

# decide SHA ALT < TSV -> "ok <detail>" or "bad <why>" for ONE alternative "<wf>:<check>".
# The newest start time decides. A run with no start time yet (queued) counts as newest, and
# runs that disagree at that same newest time are red: a tie is not a green.
# When SHA_CHECKS_EVENT is unset, it defaults to "push" (D-02 #8467: pull_request runs never satisfy
# release/tag gates); callers may set SHA_CHECKS_EVENT="" explicitly only if event-agnostic.
decide() {
    local sha=$1 wf=${2%%:*} name=${2#*:} ev=${SHA_CHECKS_EVENT-push} row
    row=$(awk -F'\t' -v s="$sha" -v w="$wf" -v n="$name" -v ev="$ev" '
        $1 == s && $2 == w && $3 == n && (ev == "" || $7 == ev) {
            ts = ($6 == "") ? "~" : $6; v = $4 "\t" $5
            if (!seen || ts "" > m "") { m = ts; best = v; tie = 0; seen = 1 }
            else if (ts "" == m "" && v != best) tie = 1 }
        END { if (seen) print (tie ? "TIE\tdisagreeing runs at one start time" : best) }')
    [ -n "$row" ] || { echo "bad no '$name' run of workflow '$wf'${ev:+ (event=$ev)} on ${sha:0:10}"; return; }
    local st cc; st=$(cut -f1 <<<"$row"); cc=$(cut -f2 <<<"$row")
    if [ "$st" = COMPLETED ] && [ "$cc" = SUCCESS ]; then echo "ok $wf / $name SUCCESS on ${sha:0:10}"
    else echo "bad newest '$name' ($wf) on ${sha:0:10} is ${st}${cc:+ $cc}"; fi
}

# judge SHA SPEC < TSV -> "ok|bad <spec> <detail>"; any alternative green makes the SPEC green.
judge() {
    local sha=$1 spec=$2 rows alt v why=""
    rows=$(cat)
    IFS='|' read -r -a alts <<<"$spec"
    for alt in "${alts[@]}"; do
        v=$(decide "$sha" "$alt" <<<"$rows")
        case "$v" in ok\ *) echo "ok $spec -- ${v#ok }"; return ;; esac
        why="${why:+$why; }${v#bad }"
    done
    echo "bad $spec -- $why"
}

main() {
    local sha=$1 rows spec v rc=0; shift
    [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "sha_checks: need a full 40-hex SHA, got '$sha'" >&2; return 2; }
    [ $# -ge 1 ] || { echo "sha_checks: need at least one SPEC" >&2; return 2; }
    if [ -n "${SHA_CHECKS_TSV:-}" ]; then rows=$(cat "$SHA_CHECKS_TSV") || rows=""
    elif ! rows=$(fetch "$sha" 2>&1); then
        for spec in "$@"; do echo "bad $spec -- the GitHub read failed, so not measured: ${rows:0:120}"; done
        return 1
    fi
    for spec in "$@"; do
        v=$(judge "$sha" "$spec" <<<"$rows"); echo "$v"
        case "$v" in ok\ *) ;; *) rc=1 ;; esac
    done
    return "$rc"
}

# full_judge SHA < rows. THE RULE: among the schedule and workflow_dispatch runs of ci.yml on exactly SHA, the
# newest FINISHED one decides, and in that one run (its newest attempt) the run itself and x86-main,
# determinism, every workspace-test-shard leg, workspace-test and gate all concluded success. "Newest" is
# read both ways, last created and last to finish: where they differ, both must pass.
# A run still going beside a finished one does not take its verdict away (it has replaced nothing, and a
# scheduled run would otherwise block every release while it runs): the ok line names it. Two exceptions
# refuse: it has already failed one of those jobs, so it is a newer red; or it is a RE-RUN, whose earlier
# verdict, which may have been red, is no longer shown.
# EXIT 0 green · 1 a run is red · 3 no finished full run to judge yet · 4 not measured (the number of shard
# legs is that of matrix-pins.workspace-test-shard at SHA, the one count ci.yml is held to).
# ONLY A RUN FROM main COUNTS: started by hand on another branch, ci.yml skips the heavy jobs, so such a run says
# nothing about the commit. The refusal names it. A branch GitHub no longer shows is not taken for main.
full_judge() {
    awk -F'\t' -v sha="$1" '
    function say(rc, why) { print "bad full-run -- " why; code = rc; exit rc }
    function look(id,    i, k, p, part, listed) {
        if (cut[id] != 0) say(4, "the job list of run " id " was cut off: not measured")
        if (cc[id] != "SUCCESS") p = "; the run concluded " cc[id]
        for (i = 1; i <= nneed; i++) {
            k = id SUBSEP need[i]; listed[need[i]] = 1
            if (!(k in job)) p = p "; " need[i] " missing"
            else if (job[k] != "COMPLETED SUCCESS") p = p "; " need[i] " " job[k]
        }
        for (k in job) { split(k, part, SUBSEP)    # a leg beyond the pinned ones counts too
            if (part[1] == id && part[2] ~ /^workspace-test-shard/ && !(part[2] in listed) && job[k] != "COMPLETED SUCCESS")
                p = p "; " part[2] " " job[k] }
        if (p != "") say(1, "ci.yml run " id " (" full[id] ") on " substr(sha, 1, 10) " is not a green full run" p)
    }
    $1 == "OID" { if ($2 == sha) seen = 1; else other = $2 }
    $1 == "PAGE" { more = $2 }
    $1 == "PIN" {
        if ($2 ~ /^[A-Za-z]/) { pins = ($2 ~ /^matrix-pins:/); mine = 0; if (pins) shards = 0 }
        else if (pins && $2 ~ /^  [A-Za-z]/) mine = ($2 ~ /^  workspace-test-shard:/)
        else if (mine && $2 ~ /^    - [{]shard: [0-9]+, shards: [0-9]+[}]/) shards++ }
    $1 == "RUN" {
        if ($4 != "schedule" && $4 != "workflow_dispatch") quick = quick " " $4
        else if ($10 != "main") off = off " " $2 " from " ($10 == "-" ? "an unknown branch" : $10)
        else { full[$2] = $4; att[$2] = $3; st[$2] = $5; cc[$2] = $6; made[$2] = $7; ended[$2] = $8; cut[$2] = $9 } }
    $1 == "JOB" { k = $2 SUBSEP $3; if (!(k in job) || $4 " " $5 != "COMPLETED SUCCESS") job[k] = $4 " " $5 }
    END {
        if (code) exit code
        if (other != "" || !seen) say(4, "GitHub did not answer about commit " sha ": not measured")
        if (more != "false") say(4, "the list of runs was cut off: not measured")
        if (shards < 1) say(4, "cannot read the shard count from ci/sections.yml at this commit: not measured")
        nneed = split("x86-main|determinism|workspace-test|gate", need, "|")
        for (i = 1; i <= shards; i++) need[++nneed] = "workspace-test-shard (" i ", " shards ")"
        for (id in full) {
            if (st[id] != "COMPLETED") {
                if (att[id] > 1) say(3, "run " id " is being re-run (attempt " att[id] ") and its earlier verdict is not shown: wait for it")
                for (i = 1; i <= nneed; i++) if (job[id, need[i]] ~ /FAILURE|TIMED_OUT/)
                    say(1, "run " id " is still going and has already failed " need[i])
                going = going " " id
                continue
            }
            if (newest == "" || made[id] > made[newest] || (made[id] == made[newest] && id + 0 > newest + 0)) newest = id
            if (last == "" || ended[id] > ended[last] || (ended[id] == ended[last] && id + 0 > last + 0)) last = id
        }
        how = ": a full run is a schedule or workflow_dispatch run of ci.yml from main on exactly this commit"
        if (off != "") how = "; not counted, not from main:" off how
        if (newest == "") {
            if (going != "") say(3, "the full run" going " is still running and none has finished: wait for it")
            if (quick != "") say(3, "only quick runs (" substr(quick, 2) ") on this commit, which skip part of the tests" how)
            say(3, "no run of ci.yml on this commit" how)
        }
        look(newest)
        if (last != newest) look(last)
        printf "ok full-run -- ci.yml run %s attempt %s (%s) on %s: the run and %d jobs SUCCESS%s\n", newest, att[newest],
            full[newest], substr(sha, 1, 10), nneed, (going == "" ? "" : " (still running, not counted:" going ")")
    }'
}

# full_judge_self_test: the judge on planted rows, no GitHub. The mode that reads such rows comes next.
full_judge_self_test() {
    local A got head T=$'\t' G H R
    A=$(printf 'a%.0s' {1..40})
    head=$(printf 'OID\t%s\nPAGE\tfalse\nPIN\tmatrix-pins:\nPIN\t  workspace-test-shard:\nPIN\t    - {shard: 1, shards: 1}' "$A")
    g() { # g <run id> <event> [branch, else main] -> the rows of one green run
        local j
        printf 'RUN\t%s\t1\t%s\tCOMPLETED\tSUCCESS\t%s\t%s\t0\t%s\n' "$1" "$2" "$1" "$1" "${3:-main}"
        for j in x86-main determinism 'workspace-test-shard (1, 1)' workspace-test gate; do printf 'JOB\t%s\t%s\tCOMPLETED\tSUCCESS\n' "$1" "$j"; done
    }
    G=$(g 1000 schedule); H=$(g 1001 schedule)                      # a green full run, and a later one
    R=${H//COMPLETED${T}SUCCESS/COMPLETED${T}FAILURE}               # the later one, red
    w() { # w <name> <want rc> <words the line must hold> <rows>
        full_judge "$A" <<<"$4" > "$d/out" 2>&1; got=$?; n=$((n + 1))
        if [ "$got" = "$2" ] && grep -qF -- "$3" "$d/out"; then printf 'ok    %-44s rc=%s\n' "$1" "$got"
        else printf 'FAIL  %-44s rc=%s want %s [%s]: %s\n' "$1" "$got" "$2" "$3" "$(cat "$d/out")"; fail=1; fi
    }
    w full_green_control                    0 'run 1000 attempt 1 (schedule)' "$head"$'\n'"$G"
    w a_green_quick_push_run_on_this_commit 3 'only quick runs (push)' "$head"$'\n'"$(g 1000 push)"
    w full_run_with_one_heavy_job_skipped   1 'x86-main COMPLETED SKIPPED' "$head"$'\n'"${G/x86-main${T}COMPLETED${T}SUCCESS/x86-main${T}COMPLETED${T}SKIPPED}"
    w one_shard_leg_missing                 1 'workspace-test-shard (1, 1) missing' "$head"$'\n'"${G/workspace-test-shard (1, 1)/other}"
    w gate_failed                           1 'gate COMPLETED FAILURE' "$head"$'\n'"${G/gate${T}COMPLETED${T}SUCCESS/gate${T}COMPLETED${T}FAILURE}"
    w run_red_though_the_named_jobs_passed  1 'the run concluded FAILURE' "$head"$'\n'"${G/schedule${T}COMPLETED${T}SUCCESS/schedule${T}COMPLETED${T}FAILURE}"
    w newer_red_beside_older_green          1 'run 1001' "$head"$'\n'"$G"$'\n'"$R"
    w running_beside_older_green            0 'still running, not counted: 1001' "$head"$'\n'"$G"$'\n'"${H//COMPLETED/IN_PROGRESS}"
    w only_a_running_full_run               3 'is still running and none has finished' "$head"$'\n'"${H//COMPLETED/IN_PROGRESS}"
    w no_run_at_all                         3 'no run of ci.yml on this commit' "$head"
    w answer_about_another_commit           4 'did not answer about commit' "${head/$A/b}"$'\n'"$G"
    w answer_cut_off                        4 'the list of runs was cut off' "${head/PAGE${T}false/PAGE${T}true}"$'\n'"$G"
    w job_list_cut_off                      4 'the job list of run 1000 was cut off' "$head"$'\n'"${G/1000${T}0${T}main/1000${T}1${T}main}"
    w shard_count_unreadable                4 'cannot read the shard count' "${head%$'\n'*}"$'\n'"$G"
    H=$(g 1001 workflow_dispatch fix/x)                             # by hand from another branch: the heavy jobs skip
    w newer_hand_run_off_main_beside_a_green 0 'run 1000' "$head"$'\n'"$G"$'\n'"${H/x86-main${T}COMPLETED${T}SUCCESS/x86-main${T}COMPLETED${T}SKIPPED}"
    w only_a_hand_run_off_main              3 '1001 from fix/x' "$head"$'\n'"$H"
    w full_run_of_an_unreadable_branch      3 '1000 from an unknown branch' "$head"$'\n'"$(g 1000 schedule -)"
}

self_test() {
    local d A B fail=0 n=0 got want
    d=$(mktemp -d) || return 2
    A=$(printf 'a%.0s' {1..40}); B=$(printf 'b%.0s' {1..40})
    t() { # t <name> <want rc> <spec> <rows...>
        local name=$1 w=$2 spec=$3; shift 3
        printf '%s\n' "$@" | sed 's/ | /\t/g; s/$/\tpush/' > "$d/rows.tsv"
        SHA_CHECKS_TSV="$d/rows.tsv" main "$A" "$spec" > "$d/out" 2>&1; got=$?
        n=$((n + 1))
        if [ "$got" = "$w" ]; then printf 'ok    %-34s rc=%s %s\n' "$name" "$got" "$(head -c 90 "$d/out")"
        else printf 'FAIL  %-34s rc=%s want %s: %s\n' "$name" "$got" "$w" "$(cat "$d/out")"; fail=1; fi
    }
    local G="CI:ci / gate"
    t green_control              0 "$G" "$A | CI | ci / gate | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t red_check_for_this_sha     1 "$G" "$A | CI | ci / gate | COMPLETED | FAILURE | 2026-10-06T10:00:00Z"
    t missing_check              1 "$G" "$A | CI | workspace-test | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t green_for_a_different_sha  1 "$G" "$B | CI | ci / gate | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t no_rows_at_all             1 "$G"
    t in_progress                1 "$G" "$A | CI | ci / gate | IN_PROGRESS |  | 2026-10-06T10:00:00Z"
    t cancelled                  1 "$G" "$A | CI | ci / gate | COMPLETED | CANCELLED | 2026-10-06T10:00:00Z"
    t skipped_is_not_green       1 "$G" "$A | CI | ci / gate | COMPLETED | SKIPPED | 2026-10-06T10:00:00Z"
    t same_name_other_workflow   1 "$G" "$A | Other | ci / gate | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t newer_red_beats_older_green 1 "$G" "$A | CI | ci / gate | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z" \
                                         "$A | CI | ci / gate | COMPLETED | FAILURE | 2026-10-06T11:00:00Z"
    t newer_green_rerun_wins     0 "$G" "$A | CI | ci / gate | COMPLETED | FAILURE | 2026-10-06T10:00:00Z" \
                                         "$A | CI | ci / gate | COMPLETED | SUCCESS | 2026-10-06T11:00:00Z"
    t same_second_tie_is_red     1 "$G" "$A | CI | ci / gate | COMPLETED | FAILURE | 2026-10-06T10:00:00Z" \
                                         "$A | CI | ci / gate | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t queued_rerun_after_green   1 "$G" "$A | CI | ci / gate | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z" \
                                         "$A | CI | ci / gate | QUEUED |  | "
    local C="CI:ci / coverage|Coverage Nightly:coverage"
    t coverage_nightly_green     0 "$C" "$A | Coverage Nightly | coverage | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t coverage_tag_green         0 "$C" "$A | CI | ci / coverage | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t coverage_red               1 "$C" "$A | Coverage Nightly | coverage | COMPLETED | FAILURE | 2026-10-06T10:00:00Z"
    t coverage_other_sha_green   1 "$C" "$B | Coverage Nightly | coverage | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    t coverage_missing           1 "$C" "$A | CI | ci / gate | COMPLETED | SUCCESS | 2026-10-06T10:00:00Z"
    # Two SPECs: one red makes the whole call red.
    printf '%s\t%s\t%s\t%s\t%s\t%s\tpush\n' "$A" CI "ci / gate" COMPLETED SUCCESS 2026-10-06T10:00:00Z > "$d/two.tsv"
    SHA_CHECKS_TSV="$d/two.tsv" main "$A" "$G" "CI:workspace-test" > "$d/out" 2>&1; got=$?; n=$((n + 1))
    if [ "$got" = 1 ] && grep -q '^bad CI:workspace-test' "$d/out"; then echo "ok    one_of_two_red                     rc=1"
    else echo "FAIL  one_of_two_red rc=$got: $(cat "$d/out")"; fail=1; fi
    # A failed GitHub read is red for every SPEC, never a skip.
    GH=false main "$A" "$G" > "$d/out" 2>&1; got=$?; n=$((n + 1))
    if [ "$got" = 1 ] && grep -q 'not measured' "$d/out"; then echo "ok    github_read_failed                 rc=1"
    else echo "FAIL  github_read_failed rc=$got: $(cat "$d/out")"; fail=1; fi
    main "abc" "$G" > /dev/null 2>&1; got=$?; n=$((n + 1))
    if [ "$got" = 2 ]; then echo "ok    short_sha_is_usage                 rc=2"; else echo "FAIL  short_sha_is_usage rc=$got"; fail=1; fi
    # D-02 (#8467): unset SHA_CHECKS_EVENT defaults to push, refusing green pull_request runs.
    printf '%s\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-10-06T10:00:00Z\tpull_request\n' "$A" > "$d/ev_pr.tsv"
    (unset SHA_CHECKS_EVENT; SHA_CHECKS_TSV="$d/ev_pr.tsv" main "$A" "CI:workspace-test") > "$d/out" 2>&1; got=$?; n=$((n + 1))
    if [ "$got" = 1 ] && grep -q 'event=push' "$d/out"; then echo "ok    unset_event_rejects_pull_request   rc=1"
    else echo "FAIL  unset_event_rejects_pull_request rc=$got: $(cat "$d/out")"; fail=1; fi
    printf '%s\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-10-06T10:00:00Z\tpush\n' "$A" > "$d/ev_push.tsv"
    (unset SHA_CHECKS_EVENT; SHA_CHECKS_TSV="$d/ev_push.tsv" main "$A" "CI:workspace-test") > "$d/out" 2>&1; got=$?; n=$((n + 1))
    if [ "$got" = 0 ]; then echo "ok    unset_event_accepts_push           rc=0"
    else echo "FAIL  unset_event_accepts_push rc=$got: $(cat "$d/out")"; fail=1; fi
    full_judge_self_test
    rm -rf "${d:?}"
    if [ "$fail" -eq 0 ]; then echo "sha_checks self-test: $n/$n"; return 0; fi
    echo "sha_checks self-test: FAILED"; return 1
}

if [ "${1:-}" = --self-test ]; then self_test; exit $?; fi
[ $# -ge 2 ] || { sed -n '2,5p' "$0" >&2; exit 2; }
main "$@"
