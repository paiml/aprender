#!/usr/bin/env bash
# sha_checks.sh -- are the named CI checks green for exactly this commit? (#4672, C316 2c)
#
#   bash scripts/release/sha_checks.sh SHA SPEC [SPEC...]   # one verdict line per SPEC
#   bash scripts/release/sha_checks.sh --self-test          # planted rows must stay red
#   bash scripts/release/sha_checks.sh --full SHA           # one verdict line: a green FULL run of ci.yml on SHA?
#
# --full is asked before a tag and before a publish. A push to main runs only the quick test tier
# (scripts/ci_test_tier.sh); the full tier is a schedule or workflow_dispatch run, so only those count.
# The rule and its exit codes are above full_judge. SHA_CHECKS_EVENT and SHA_CHECKS_TSV do not apply.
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

# full_fetch SHA -> TSV rows of one paginated query: OID <commit answered for>, PAGE <more pages left>,
# PIN <line of ci/sections.yml at that commit>, RUN <id attempt event status conclusion created updated
# jobs-not-returned branch, "-" for none> and JOB <run id, name, status, conclusion> for ci.yml's runs. LATEST = newest attempt.
full_fetch() {
    local q='query($o:String!,$n:String!,$s:GitObjectID!,$endCursor:String){repository(owner:$o,name:$n){object(oid:$s){... on Commit{oid file(path:"ci/sections.yml"){object{... on Blob{text isTruncated}}} checkSuites(first:100,after:$endCursor){pageInfo{hasNextPage endCursor} nodes{status conclusion branch{name} workflowRun{databaseId runAttempt event createdAt updatedAt file{path}} checkRuns(first:100,filterBy:{checkType:LATEST}){totalCount nodes{name status conclusion}}}}}}}}'
    "$GH" api graphql --paginate -f query="$q" -f o="${REPO%%/*}" -f n="${REPO#*/}" -f s="$1" --jq '
        .data.repository.object as $c
        | ["OID", $c.oid], ["PAGE", ($c.checkSuites.pageInfo.hasNextPage | tostring)],
          ($c.file.object // {} | select(.isTruncated == false) | .text | split("\n")[]
           | select(test("^([A-Za-z]|  [A-Za-z]|    - [{]shard)")) | ["PIN", .]),
          ($c.checkSuites.nodes[] | select(.workflowRun.file.path == ".github/workflows/ci.yml")
           | (.branch.name // "-") as $b | .workflowRun as $r
           | ["RUN", $r.databaseId, $r.runAttempt, $r.event, .status, (.conclusion // "-"), $r.createdAt,
              $r.updatedAt, (.checkRuns.totalCount - (.checkRuns.nodes | length)), $b],
             (.checkRuns.nodes[] | ["JOB", $r.databaseId, .name, .status, (.conclusion // "-")]))
        | @tsv'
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
    awk -F'\t' -v sha="$1" -v repo="$REPO" '
    function say(rc, why) { print "bad full-run -- " why; code = rc; exit rc }
    function rerun(id) { return "; once it has ended: gh run rerun " id " --repo " repo " (GitHub allows that for 30 days)" }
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
        if (p != "") say(1, "ci.yml run " id " (" full[id] ") on " substr(sha, 1, 10) " is not a green full run" p rerun(id))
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
                    say(1, "run " id " is still going and has already failed " need[i] rerun(id))
                going = going " " id
                continue
            }
            if (newest == "" || made[id] > made[newest] || (made[id] == made[newest] && id + 0 > newest + 0)) newest = id
            if (last == "" || ended[id] > ended[last] || (ended[id] == ended[last] && id + 0 > last + 0)) last = id
        }
        how = ": a full run is a schedule or workflow_dispatch run of ci.yml from main on exactly this commit"
        if (off != "") how = "; not counted, not from main:" off how
        how = how "; one can be started only while the commit is the head of main (gh workflow run ci.yml --repo " repo " --ref main); for an older commit, an old tag, or a commit only on a release branch there is none: release a newer version from main"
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

full() {
    local sha=${1:-} rows
    if [ $# -ne 1 ] || ! [[ "$sha" =~ ^[0-9a-f]{40}$ ]]; then
        echo "sha_checks: --full needs one full 40-hex SHA, got '$*'" >&2; return 2
    fi
    # in release.yml the step's GH_TOKEN reads another repository; NDB_GH_TOKEN, when set, reads this one
    [ -z "${NDB_GH_TOKEN:-}" ] || local -x GH_TOKEN="$NDB_GH_TOKEN"
    if ! rows=$(full_fetch "$sha" 2>&1); then
        echo "bad full-run -- the GitHub read failed, so not measured (this says nothing about the commit: ask again): ${rows:0:160}"; return 4
    fi
    full_judge "$sha" <<<"$rows"
}

# full_self_test: planted rows for --full, served by fake_gh_full_run.sh through the real --jq filter above.
full_self_test() {
    local fake A B got
    local f="schedule"                                   # a green full run
    local r="schedule concl=FAILURE gate=FAILURE"        # a red one
    local go="status=IN_PROGRESS concl=- gate=-"         # one still going
    fake="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fake_gh_full_run.sh" || return 2
    A=$(printf 'a%.0s' {1..40}); B=$(printf 'b%.0s' {1..40})
    u() { # u <name> <want rc> <words the line must hold> <FAKE_FULL_RUN>
        GH="$fake" FAKE_FULL_RUN="$4" full "$A" > "$d/out" 2>&1; got=$?; n=$((n + 1))
        if [ "$got" = "$2" ] && grep -qF -- "$3" "$d/out"; then printf 'ok    %-44s rc=%s\n' "$1" "$got"
        else printf 'FAIL  %-44s rc=%s want %s [%s]: %s\n' "$1" "$got" "$2" "$3" "$(cat "$d/out")"; fail=1; fi
    }
    u full_green_control                    0 'run 1000 attempt 1 (schedule)' "$f"
    u full_hand_started_green               0 '(workflow_dispatch)' "workflow_dispatch"
    u a_green_quick_push_run_on_this_commit 3 'only quick runs (push)' "push"
    u a_green_pull_request_run              3 'only quick runs (pull_request)' "pull_request"
    u a_green_merge_group_run               3 'only quick runs (merge_group)' "merge_group"
    u full_run_with_one_heavy_job_skipped   1 'x86-main COMPLETED SKIPPED' "$f x86-main=SKIPPED"
    u determinism_skipped                   1 'determinism COMPLETED SKIPPED' "$f determinism=SKIPPED"
    u one_shard_leg_missing                 1 'workspace-test-shard (3, 4) missing' "$f shard3=-"
    u one_shard_leg_cancelled               1 'workspace-test-shard (2, 4) COMPLETED CANCELLED' "$f shard2=CANCELLED"
    u shard_matrix_never_expanded           1 'workspace-test-shard COMPLETED SKIPPED' "$f shard1=- shard2=- shard3=- shard4=- workspace-test-shard=SKIPPED"
    u one_shard_leg_more_than_the_pins      1 'workspace-test-shard (5, 4) COMPLETED FAILURE' "$f shard5=FAILURE"
    u pins_name_a_leg_the_run_lacks         1 'workspace-test-shard (5, 5) missing' "@pins=5;$f"
    u workspace_test_missing                1 'workspace-test missing' "$f workspace-test=-"
    u gate_failed                           1 'gate COMPLETED FAILURE' "$f gate=FAILURE"
    u gate_twice_one_failed                 1 'gate COMPLETED FAILURE' "$f gate+=FAILURE"
    u run_red_though_the_named_jobs_passed  1 'the run concluded FAILURE' "$f concl=FAILURE"
    u run_cancelled                         1 'the run concluded CANCELLED' "$f concl=CANCELLED"
    u newer_red_beside_older_green          1 'run 1001' "$f;$r"
    u newer_green_after_older_red           0 'run 1001' "$r;$f"
    u older_run_that_ended_red_last         1 'run 1000' "$r made=01 ended=09;$f made=02 ended=03"
    u right_jobs_green_but_from_two_runs    1 'x86-main COMPLETED SKIPPED' "$f shard1=- shard2=-;$f shard3=- shard4=- x86-main=SKIPPED"
    u running_beside_older_green            0 'still running, not counted: 1001' "$f;$f $go x86-main=RUNNING"
    u running_one_has_already_failed        1 'run 1001 is still going and has already failed x86-main' "$f;$f $go x86-main=FAILURE"
    u only_a_running_full_run               3 'is still running and none has finished' "$f $go x86-main=RUNNING"
    u rerun_in_flight_beside_a_green        3 'run 1001 is being re-run (attempt 2)' "$f;$f $go attempt=2"
    u green_second_attempt                  0 'attempt 2' "$f attempt=2"
    u no_run_at_all                         3 'no run of ci.yml on this commit' "@none"
    u green_run_of_another_workflow         3 'no run of ci.yml on this commit' "$f path=.github/workflows/nightly.yml"
    u runs_are_on_another_commit            3 'no run of ci.yml on this commit' "@sha=$B;$f"
    u newer_hand_run_off_main_beside_a_green 0 'run 1000' "$f;workflow_dispatch branch=fix/x x86-main=SKIPPED"
    u only_a_hand_run_off_main              3 '1000 from fix/x' "workflow_dispatch branch=fix/x"
    u full_run_of_an_unreadable_branch      3 '1000 from an unknown branch' "$f branch=-"
    u answer_about_another_commit           4 'did not answer about commit' "@oid=$B;$f"
    u answer_cut_off                        4 'the list of runs was cut off' "@more;$f"
    u job_list_cut_off                      4 'the job list of run 1000 was cut off' "@cut;$f"
    u red_on_the_second_page                1 'run 1001' "@page2;$f;$r"
    u shard_count_unreadable                4 'cannot read the shard count' "@truncated;$f"
    u read_failed                           4 'the GitHub read failed' ""
    u a_failed_read_is_no_verdict           4 'says nothing about the commit' ""
    u no_run_names_the_hand_start           3 'gh workflow run ci.yml --repo paiml/aprender --ref main' "@none"
    u no_run_says_release_branch_gets_none  3 'only on a release branch there is none' "@none"
    u a_red_run_names_the_rerun             1 'gh run rerun 1000 --repo paiml/aprender' "$r"
    FAKE_WANT_TOKEN=own GH_TOKEN=other NDB_GH_TOKEN=own u the_repository_token_is_preferred 0 'run 1000' "$f"
    FAKE_WANT_TOKEN=own GH_TOKEN=own NDB_GH_TOKEN='' u without_it_gh_token_is_used 0 'run 1000' "$f"
    printf '%s\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-10-06T10:00:00Z\tschedule\n' "$A" > "$d/full.tsv"
    SHA_CHECKS_TSV="$d/full.tsv" SHA_CHECKS_EVENT=push u rows_file_and_event_do_not_apply 3 'only quick runs (push)' "push"
    full abc > /dev/null 2>&1; got=$?; n=$((n + 1))
    if [ "$got" = 2 ]; then echo "ok    full_short_sha_is_usage                    rc=2"; else echo "FAIL  full_short_sha_is_usage rc=$got"; fail=1; fi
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
    full_self_test
    rm -rf "${d:?}"
    if [ "$fail" -eq 0 ]; then echo "sha_checks self-test: $n/$n"; return 0; fi
    echo "sha_checks self-test: FAILED"; return 1
}

if [ "${1:-}" = --self-test ]; then self_test; exit $?; fi
if [ "${1:-}" = --full ]; then shift; full "$@"; exit $?; fi
[ $# -ge 2 ] || { sed -n '2,5p' "$0" >&2; exit 2; }
main "$@"
