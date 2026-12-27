#!/usr/bin/env bash
# release_lanes.sh — the nightly producers for the clean-room release lanes (#4720, 0702-P3; BLD-002).
#
#   bash scripts/release/release_lanes.sh measure cleanroom-gpu         # judge this run's b2-gpu job
#   bash scripts/release/release_lanes.sh measure cleanroom-cpu         # judge paiml/infra's clean-room run on C
#   bash scripts/release/release_lanes.sh measure publish-dryrun ROOT   # rc_publish_gate.sh --verify ROOT
#   bash scripts/release/release_lanes.sh measure assets                # judge this run's dry binary-release jobs
#   bash scripts/release/release_lanes.sh measured-cpu --cache DIR      # every commit infra's clean-room measured
#   bash scripts/release/release_lanes.sh assert-head REF               # a lane job's proof that it ran on REF
#   bash scripts/release/release_lanes.sh --self-test | --mutants
#
# WHO READS THIS. nightly_train.sh reads a lane as the newest completed run of its producer on C (the head of the
# night's scheduled nightly.yml run):
# green when every job whose name matches the lane ran to success at attempt 1, red when one failed, and
# not_measured when the matched job was skipped or cancelled, or there is no run on C. This script is the
# producer half, run by .github/workflows/release-lanes-nightly.yml, where each lane has two jobs:
#   `measure: <lane>`  runs `measure <lane>`, which prints one verdict and writes `verdict` and `reason` to
#                      GITHUB_OUTPUT. It exits 0 whatever the verdict: the verdict travels in the outputs.
#   `<lane>`           the job the train matches. It runs only when the verdict is green or red, and exits 0 or
#                      1. On not_measured it is SKIPPED, which the train reads as not_measured. A measure job
#                      that dies writes no output, so its lane job is skipped too. No path from a crash to a pass.
#
# THE LANES. C is the workflow's `needs.pick.outputs.c` (#5082), passed in as LANES_REF: the rehearsal's pick when
# release-rehearsal-nightly.yml calls the workflow (B1 Q1, Q3), else on the schedule the commit tonight's nightly.yml
# measured (lanes_pick_c.sh; none is not_measured, never main's head), else (a dispatch) its github.sha.
# GITHUB_SHA is never C in a called run (it is the caller's commit), so no lane reads it. A called
# run's job names start with the caller job's name: LANES_CALLER names it, and the judged prefixes carry it.
# Every lane job checks out C and runs `assert-head C` first, so a lane job that ran on another commit fails.
#   cleanroom-gpu   b2-gpu.yml called with ref=C. green: every b2-gpu job succeeded. red: a step that is not a
#                   precondition failed, in a job that ended failure or timed_out (a step cancelled inside such
#                   a job counts as failed). not_measured: a precondition failed (checkout, the commit assert,
#                   no CUDA device), or the job ended cancelled or skipped. A job GitHub reports as cancelled
#                   when it hits timeout-minutes therefore reads not_measured, never green.
#   cleanroom-cpu   paiml/infra clean-room.yml, job `clean-room (aprender)`: the newest one that tested C, read
#                   the way the release driver reads it (cascade-publish.sh clean_room_gate): the log carries
#                   exactly one structured `tested-sha:` record, and `Assert the commit under test` succeeded.
#                   green: success at attempt 1. red: failure, timed_out or startup_failure, or success only at
#                   attempt 2 or later. not_measured: no read token, no infra run tested C, still running.
#                   paiml/infra is private and GITHUB_TOKEN cannot read it: INFRA_TOKEN comes from the
#                   repository secret INFRA_ACTIONS_READ (Actions: read on paiml/infra), and without it the
#                   lane says so every night instead of guessing.
#   publish-dryrun  rc_publish_gate.sh --verify ROOT (graph, pathonly, `cargo package --locked` with verify).
#                   Its exits map 0 green, 1 red, 2 not_measured. The gate is only meaningful on a BUMPED tree:
#                   at a version crates.io already has, `^X` resolves the registry's newer copy (the gate's own
#                   header calls it a false red). So while main's version is at or below crates.io's newest the
#                   lane is not_measured and the gate is not run. `cascade-publish.sh --check` is printed as a
#                   receipt and never decides.
#   assets          (wired with the binary-release.yml dry mode, #4720 P3b) binary-release.yml called dry at C:
#                   every asset built and smoke-run. Same judge as cleanroom-gpu, with that workflow's
#                   precondition steps.
#
# THE MEASURED COMMITS (B1 Q1: C is the newest main commit both the models bundle and an infra clean-room run
# measured). `measured-cpu` prints one `sha TAB green|red TAB run-id` line per commit the newest infra runs
# measured, newest run first, each judged exactly as `measure cleanroom-cpu` judges C. It reads with gh as
# INFRA_TOKEN, every read sent with the ETag cached in DIR (a 304 reuses DIR's copy), and keeps the rate floor
# (a fifth of the token's limit, capped at 1000). No token, the floor reached, or any read that failed, a job
# log's included, is exit 2: not_measured, never an empty list. An empty list at exit 0 is a read that found none.
#
# EXIT  measure: 0 when a verdict was written · 3 a caller error. measured-cpu: 0 read · 2 not_measured · 3.
#       assert-head: 0 HEAD is REF (prints `tested-sha: REF`) · 1 it is not. --self-test / --mutants: 0 green, 1 red.
set -uo pipefail
PROG=release_lanes
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS="$(cd -- "$HERE/.." && pwd)"
SCRIPT_PATH="$HERE/$(basename -- "${BASH_SOURCE[0]}")"
WORKFLOW="$HERE/../../.github/workflows/nightly.yml"
TAB=$'\t'
API="${GITHUB_API_URL:-https://api.github.com}"
INFRA_REPO=paiml/infra
INFRA_WORKFLOW=clean-room.yml
INFRA_JOB='clean-room (aprender)'
INFRA_ASSERT='Assert the commit under test'   # the step whose success makes the log's tested-sha count
INFRA_RUNS=6            # newest infra runs searched for the one that tested C
INFRA_SCHED_RUNS=10     # newest scheduled infra runs also searched (immune to workflow_dispatch bursts)
INFRA_MAX_LOGS=16       # job logs read at most (INFRA_RUNS + INFRA_SCHED_RUNS; dispatches never starve schedule)  # MUTANT-ANCHOR: m58
RATE_FLOOR=1000         # measured-cpu reads nothing below min(this, a fifth of the limit), as nightly_train.sh
INDEX_URL="${RELEASE_LANES_INDEX_URL:-https://index.crates.io/ap/re/aprender}"
# the lanes release-lanes-nightly.yml wires (the self-test checks each one's two jobs)
WIRED_LANES='cleanroom-gpu cleanroom-cpu publish-dryrun'
# the caller job whose called jobs a lane judges, and the steps whose failure means "could not run here"
GPU_PREFIX='b2-gpu at C / b2-gpu (aprender-gpu, yoga sm_89)'  # one job: a called run lists the file's other jobs as skipped  # MUTANT-ANCHOR: m59
GPU_ENV='^(Set up job|Complete job|Set up runner|Run actions/checkout@.*|Assert the commit under test|A CUDA device is visible|Post .*)$'
ASSETS_PREFIX='binary-release dry at C'
ASSETS_ENV='^(Set up job|Complete job|Set up runner|Run actions/checkout@.*|Checkout.*|Resolve release tag|Preflight .*|Post .*)$'

caller_error() { printf '%s: caller error: %s\n' "$PROG" "$*" >&2; exit 3; }
tsv() { local IFS="$TAB"; printf '%s\n' "$*"; }
# called PREFIX -> PREFIX as this run's job names carry it: after the caller job's name when the workflow was called
called() { printf '%s%s\n' "${LANES_CALLER:+$LANES_CALLER / }" "$1"; }  # MUTANT-ANCHOR: m34

# ---------------------------------------------------------------- pure judges: print VERDICT, TAB, REASON --------
# judge_jobs PREFIX ENV_RE (a run's jobs JSON on stdin). A lane judges the job `PREFIX` and those named `PREFIX / ...`
# (a called workflow's jobs carry the caller job's name). A failed job is red unless the step that failed is a
# precondition (ENV_RE); a job that failed with no failed step recorded is not_measured. One red outranks any
# number of preconditions that could not run. A step cancelled inside a failed job is a timeout: it failed.
judge_jobs() {
    jq -r --arg p "$1" --arg env "$2" '
        def cut: (.conclusion == "failure" or .conclusion == "timed_out");
        def failed_step: [.steps[]? | select(.conclusion == "failure" or .conclusion == "timed_out" or .conclusion == "cancelled") | .name][0] // "";  # MUTANT-ANCHOR: m10
        [.jobs[]? | select(.name == $p or (.name | startswith($p + " / ")))] as $js  # MUTANT-ANCHOR: m18
        | if ($js | length) == 0 then "not_measured\tno job named \($p) in this run"
          elif any($js[]; .status != "completed") then  # MUTANT-ANCHOR: m03
            ($js | map(select(.status != "completed"))[0]) as $j | "not_measured\t\($j.name) is still \($j.status)"
          else
            [$js[] | select(cut) | {name, step: failed_step}] as $f
            # MUTANT-ANCHOR: m02
            | [$f[] | select(.step != "" and (.step | test($env) | not))] as $red  # MUTANT-ANCHOR: m01
            | if ($red | length) > 0 then
                "red\t\($red[0].name): step \"\($red[0].step)\" failed" + (if ($red | length) > 1 then " (+\(($red | length) - 1) more job(s))" else "" end)
              elif ($f | length) > 0 then
                if $f[0].step == "" then "not_measured\t\($f[0].name) failed with no failed step recorded (runner lost?)"
                else "not_measured\t\($f[0].name): precondition step \"\($f[0].step)\" failed, so the code was not measured" end
              elif any($js[]; .conclusion != "success") then  # MUTANT-ANCHOR: m04
                ($js | map(select(.conclusion != "success"))[0]) as $j | "not_measured\t\($j.name) ended \($j.conclusion)"
              else "green\tall \($js | length) job(s) of \($p) succeeded" end
          end' 2>/dev/null || printf 'not_measured\tthe job list did not parse\n'
}

# judge_cpu C (TSV on stdin, newest run first: run_id attempt status conclusion tested_sha). The newest row that
# tested C decides. A row still running has tested_sha "?" (its log is not readable yet). A row that tested another
# commit is named in the reason only when its sha is as long as C's.
judge_cpu() {
    awk -F '\t' -v c="$1" -v shalen="${#1}" '
        NF >= 5 && $5 == c { found = 1  # MUTANT-ANCHOR: m06
            if ($3 != "completed") { printf "not_measured\tinfra run %s on C is still %s\n", $1, $3; exit }
            if ($4 == "success" && $2 == 1) { printf "green\tinfra run %s tested C: success at attempt 1\n", $1; exit }  # MUTANT-ANCHOR: m05
            if ($4 == "success") { printf "red\tinfra run %s tested C: success only at attempt %s, a retried green is not a green\n", $1, $2; exit }
            if ($4 == "failure" || $4 == "timed_out" || $4 == "startup_failure") { printf "red\tinfra run %s tested C: %s\n", $1, $4; exit }  # MUTANT-ANCHOR: m17
            printf "not_measured\tinfra run %s tested C and ended %s\n", $1, $4; exit }
        NF >= 5 && $3 != "completed" && run == "" { run = $1 }
        NF >= 5 && $3 == "completed" && $5 ~ /^[0-9a-f]+$/ && length($5) == shalen && newest == "" { newest = substr($5, 1, 12) }
        END { if (found) exit
            if (run != "") printf "not_measured\tinfra run %s is still running; no finished run tested C yet\n", run
            else if (newest != "") printf "not_measured\tno infra clean-room run tested C; the newest tested %s\n", newest
            else printf "not_measured\tno finished clean-room (aprender) job in the newest infra runs\n" }'
}

# is_bumped MAIN REGISTRY_NEWEST -> 0 when main's release (x.y.z, prerelease and build cut off) is above crates.io's
# newest (sort -V, not strings). A prerelease of a published version (0.70.1-rc.1 vs 0.70.1) is NOT bumped: `^0.70.1-rc.1`
# matches the published 0.70.1, the same false red.
is_bumped() {
    # MUTANT-ANCHOR: m21
    local m="${1%%[-+]*}" r="${2%%[-+]*}"  # MUTANT-ANCHOR: m15
    [ -n "$m" ] && [ -n "$r" ] && [ "$m" != "$r" ] && [ "$(printf '%s\n%s\n' "$r" "$m" | sort -V | tail -n 1)" = "$m" ]  # MUTANT-ANCHOR: m11
}

# registry_newest (the crates.io sparse index lines on stdin) -> the newest version that is not yanked
registry_newest() {
    jq -r 'select(.yanked | not) | .vers' 2>/dev/null | sort -V | tail -n 1  # MUTANT-ANCHOR: m16
}

# judge_dryrun RC MAIN_VERSION REGISTRY_NEWEST. RC is `-` when the gate was not run.
judge_dryrun() {
    local rc=$1 main=$2 reg=$3
    [ -n "$main" ] || { printf 'not_measured\tcargo metadata named no version for aprender at C\n'; return; }
    [ -n "$reg" ] || { printf 'not_measured\tthe crates.io index for aprender was not read\n'; return; }
    if ! is_bumped "$main" "$reg"; then  # MUTANT-ANCHOR: m07
        printf 'not_measured\tmain is %s and crates.io already has %s: --verify would resolve the registry copy (the gate'"'"'s documented false red); main must be bumped first (BLD-002 R3)\n' "$main" "$reg"
        return
    fi
    case "$rc" in
        0) printf 'green\trc_publish_gate --verify green at %s (crates.io newest %s)\n' "$main" "$reg" ;;  # MUTANT-ANCHOR: m08
        1) printf 'red\trc_publish_gate --verify found a publish defect at %s\n' "$main" ;;
        -) printf 'not_measured\trc_publish_gate was not run\n' ;;
        *) printf 'not_measured\trc_publish_gate could not measure (exit %s)\n' "$rc" ;;
    esac
}

# tested_sha (a clean-room job log on stdin) -> the tested commit, or nothing. The release driver's rule
# (cascade-publish.sh clean_room_tested_shas/_abbrevs + clean_room_gate): the DISTINCT structured `tested-sha:`
# records, and only exactly one full lowercase 40-hex sha counts; beside it, at most one legacy `commit:` record,
# and that one a prefix of the sha. Anything else is a log that proves no commit. A log with only the legacy record
# predates infra#621 and reads as no commit too (the driver resolves it with git; a lane need not).
# It reads the whole log, so the download is never cut off mid-stream.
tested_sha() {
    local log s a
    log="$(tr -d '\r')"
    s="$(printf '%s\n' "$log" | { grep -E '^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+Z )?[[:space:]]*tested-sha: .+$' || true; } \
        | sed -E 's/^.*tested-sha: //; s/[[:space:]]+$//' | sort -u)"  # MUTANT-ANCHOR: m20
    a="$(printf '%s\n' "$log" | { grep -E '^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+Z )?    commit:  [0-9a-f]{7,40}$' || true; } \
        | sed -E 's/^.*    commit:  //' | sort -u)"  # MUTANT-ANCHOR: m20
    [[ "$s" =~ ^[0-9a-f]{40}$ ]] || return 0
    case "$a" in
        "") ;;
        *$'\n'*) return 0 ;;  # MUTANT-ANCHOR: m23
        *) case "$s" in "$a"*) ;; *) return 0 ;; esac ;;  # MUTANT-ANCHOR: m24
    esac
    printf '%s\n' "$s"
}

# emit LANE (one judge line on stdin) -> GITHUB_OUTPUT verdict/reason, a summary row, one printed line. Anything
# but green/red/not_measured is not_measured: a judge that printed nonsense measured nothing.
emit() {
    local lane=$1 line v r
    IFS= read -r line || line=""
    v="${line%%"$TAB"*}"; r="${line#*"$TAB"}"
    [ "$r" != "$line" ] || r=""
    case "$v" in
        green|red|not_measured) ;;  # MUTANT-ANCHOR: m09
        *) r="the judge printed no verdict (got: ${line:0:80})"; v=not_measured ;;
    esac
    r="$(printf '%s' "$r" | tr -d '\r\n')"  # MUTANT-ANCHOR: m19
    if [ -n "${GITHUB_OUTPUT:-}" ]; then printf 'verdict=%s\nreason=%s\n' "$v" "$r" >> "$GITHUB_OUTPUT" || return 3; fi
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then printf '**%s: %s** — %s\n' "$lane" "$v" "$r" >> "$GITHUB_STEP_SUMMARY"; fi
    printf '%s %s: %s — %s\n' "$PROG" "$lane" "$v" "$r"
}

# ---------------------------------------------------------------- the reads (network) -----------------------------
# api URL TOKEN -> the body; non-zero on any HTTP error. A log download redirects to a signed blob URL on another
# host, and curl drops the Authorization header on that hop. The token goes in through a header file (printf is a
# builtin), so it never sits in curl's argv where any process on the runner could read it.
api() {
    # MUTANT-ANCHOR: m25
    curl -fsSL --max-time 120 -H @<(printf 'Authorization: Bearer %s\n' "$2") -H "Accept: application/vnd.github+json" \
        -H "X-GitHub-Api-Version: 2022-11-28" "$1"
}

# this run's jobs (GITHUB_TOKEN, actions: read)
run_jobs() {
    [ -n "${GH_TOKEN:-}" ] && [ -n "${GITHUB_REPOSITORY:-}" ] && [ -n "${GITHUB_RUN_ID:-}" ] || return 1
    api "$API/repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/attempts/${GITHUB_RUN_ATTEMPT:-1}/jobs?per_page=100" "$GH_TOKEN"
}

measure_jobs() {   # measure_jobs PREFIX ENV_RE
    local js
    js="$(run_jobs)" || { printf 'not_measured\tthis run'"'"'s job list was not read\n'; return; }
    printf '%s\n' "$js" | judge_jobs "$1" "$2"
}

# infra_job (a run's jobs JSON on stdin) -> "id status conclusion assert-status/assert-conclusion" of the
# `clean-room (aprender)` job, or nothing; a missing assert step reads absent/-
infra_job() {
    jq -r --arg n "$INFRA_JOB" --arg a "$INFRA_ASSERT" \
        '[.jobs[] | select(.name == $n)][0] // empty
         | ([.steps[]? | select(.name == $a)][0] // {status: "absent", conclusion: null}) as $s
         | "\(.id) \(.status) \(.conclusion // "-") \($s.status)/\($s.conclusion // "-")"' 2>/dev/null
}

# log_proves STATUS ASSERT -> 0 when the job's log may name its commit: the job completed and its commit assert
# succeeded. A log whose assert did not succeed proves no commit, whatever it prints (the release driver's rule).
log_proves() {
    [ "$1" = completed ] && [ "$2" = completed/success ]  # MUTANT-ANCHOR: m22
}

# infra_curl PATH -> the body of API PATH, read with INFRA_TOKEN (measure's read)
infra_curl() { api "$API/$1" "$INFRA_TOKEN"; }

# infra_gh PATH -> the body of API PATH, read as INFRA_TOKEN and cached in INFRA_CACHE (measured-cpu's read).
# Completed job logs (*/logs) are read with infra_curl (never gh api -i, which in gh >= 2.108 refuses ANSI escape
# sequences after printing HTTP 200 headers) and cached once non-empty. JSON endpoints use gh api -i with ETag:
# 200 with exit 0 refreshes the cache (a non-zero gh exit on 200 is a failed read); 304 reuses it, and a 304 with
# nothing cached is a failed read, as is any other status.
infra_gh() {
    local k st rc=0 hdr=()
    k="$INFRA_CACHE/$(printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_')"
    case "$1" in
        */logs)
            if [ -s "$k.body" ]; then cat -- "$k.body"; return 0; fi
            infra_curl "$1" > "$k.body.tmp" 2> "$k.err" || { printf "infra_gh: GET %s -> curl failed (%s)\n" "$1" "$(head -c 160 -- "$k.err" | tr "\n" " ")" >&2; rm -f -- "$k.body.tmp"; return 1; }  # MUTANT-ANCHOR: m62
            mv -f -- "$k.body.tmp" "$k.body" || return 1
            cat -- "$k.body"; return 0 ;;
    esac
    [ -s "$k.etag" ] && [ -f "$k.body" ] && hdr=(-H "If-None-Match: $(cat -- "$k.etag")")  # MUTANT-ANCHOR: m46
    GH_TOKEN="$INFRA_TOKEN" gh api -i "${hdr[@]}" "$1" > "$k.http" 2> "$k.err" || rc=$?  # MUTANT-ANCHOR: m43
    st="$(awk 'NR == 1 { print $2; exit }' "$k.http")"
    case "$st" in
        200) awk 'f { print } /^\r?$/ { f = 1 }' "$k.http" > "$k.body" || return 1  # MUTANT-ANCHOR: m44
             [ "$rc" -eq 0 ] || { rm -f -- "$k.body"; printf "infra_gh: GET %s -> HTTP 200 failed (exit %s: %s)\n" "$1" "$rc" "$(head -c 160 -- "$k.err" | tr "\n" " ")" >&2; return 1; }  # MUTANT-ANCHOR: m61
             awk 'tolower($1) == "etag:" { sub(/\r$/, ""); sub(/^[^:]*: */, ""); print; exit }' "$k.http" > "$k.etag" ;;
        304) [ -f "$k.body" ] || { echo "infra_gh: GET $1 -> HTTP 304 and nothing cached" >&2; return 1; } ;;  # MUTANT-ANCHOR: m28
        *) printf "infra_gh: GET %s -> HTTP %s (%s)\n" "$1" "${st:-none}" "$(head -c 160 -- "$k.err" | tr "\n" " ")" >&2; return 1 ;;  # MUTANT-ANCHOR: m53
    esac
    cat -- "$k.body"
}

# infra_rows C [GET] -> the TSV judge_cpu reads, newest run first; stops at the first run that tested C (an empty C
# reads them all). GET PATH prints an API path's body (infra_curl by default). When INFRA_DIAG is set, appends one
# diagnostic TSV row per inspected run (id attempt jst jcon sha why), including runs with no matching job. Any read
# that fails, a job log's included, fails the whole read: a log that could not be fetched is never a run that tested nothing.
infra_rows() {
    local get=${2:-infra_curl} diag=${INFRA_DIAG:-} runs sruns ids id att jobs jid jst jcon jassert sha log bytes why logs=0
    runs="$("$get" "repos/$INFRA_REPO/actions/workflows/$INFRA_WORKFLOW/runs?per_page=$INFRA_RUNS")" || return 1
    sruns="$("$get" "repos/$INFRA_REPO/actions/workflows/$INFRA_WORKFLOW/runs?event=schedule&per_page=$INFRA_SCHED_RUNS")" || return 1  # MUTANT-ANCHOR: m57
    ids="$( { printf '%s\n' "$runs" | jq -r '.workflow_runs[] | "\(.id) \(.run_attempt)"' || exit 1
              printf '%s\n' "$sruns" | jq -r '.workflow_runs[] | "\(.id) \(.run_attempt)"' || exit 1; } \
            | awk '!seen[$1]++' | sort -rn -k1,1)" || return 1
    while read -r id att; do
        [ -n "$id" ] || continue
        jobs="$("$get" "repos/$INFRA_REPO/actions/runs/$id/jobs?per_page=100")" || return 1
        jid=""; jst=""; jcon=""; jassert=""
        read -r jid jst jcon jassert < <(printf '%s\n' "$jobs" | infra_job)
        if [ -z "$jid" ]; then
            [ -z "$diag" ] || printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$att" "absent" "-" "?" "no job '$INFRA_JOB', assert=absent/- log=not_fetched" >> "$diag"
            continue
        fi
        sha="?"
        if ! log_proves "$jst" "$jassert"; then
            why="assert=$jassert log=not_fetched"
        elif [ "$logs" -ge "$INFRA_MAX_LOGS" ]; then
            why="assert=$jassert log cap reached $logs/$INFRA_MAX_LOGS"
        else
            logs=$((logs + 1))
            log="$("$get" "repos/$INFRA_REPO/actions/jobs/$jid/logs")" || return 1  # MUTANT-ANCHOR: m27
            bytes="$(printf '%s' "$log" | wc -c)"
            if [ "$bytes" -eq 0 ]; then  # MUTANT-ANCHOR: m60
                printf 'infra_rows: run %s job %s (%s) asserted its commit (%s) but log read returned 0B (failed read)\n' "$id" "$jid" "$INFRA_JOB" "$jassert" >&2
                return 1
            fi
            sha="$(printf '%s\n' "$log" | tested_sha)"
            if [ -n "$sha" ]; then
                why="assert=$jassert log=${bytes}B"
            else
                sha="?"
                if [[ $log == *'tested-sha: '* ]]; then
                    why="assert=$jassert log=${bytes}B invalid tested-sha"
                else
                    why="assert=$jassert log=${bytes}B no tested-sha line"
                fi
            fi
        fi
        [ -z "$diag" ] || printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$att" "$jst" "$jcon" "$sha" "$why" >> "$diag"
        tsv "$id" "$att" "$jst" "$jcon" "$sha"
        [ "$sha" != "$1" ] || return 0
    done <<< "$ids"
}

measure_cpu() {
    local c=$1 rows
    [ -n "${INFRA_TOKEN:-}" ] || { printf 'not_measured\tno infra read token: repository secret INFRA_ACTIONS_READ is unset, and paiml/infra is private\n'; return; }
    rows="$(infra_rows "$c")" || { printf 'not_measured\tpaiml/infra clean-room runs were not read\n'; return; }
    printf '%s\n' "$rows" | judge_cpu "$c"
}

# measured_cpu CACHE -> "sha TAB green|red TAB run" for each commit the newest infra clean-room runs measured, newest
# run first (THE MEASURED COMMITS). rc 2 with the reason on stderr: no token, the floor reached, a read failed.
measured_cpu() {
    local INFRA_CACHE=$1 lim rem fl rows sha v
    [ -n "${INFRA_TOKEN:-}" ] || { echo "not_measured: no infra read token (INFRA_ACTIONS_READ); paiml/infra is private" >&2; return 2; }
    mkdir -p -- "$INFRA_CACHE" || return 2
    # a gh config dir the runner user cannot read makes every gh call fail ("failed to load config ... permission denied")
    # though the token is fine: use a private one under the cache instead. A readable config dir is left alone.
    if [ -n "${GH_CONFIG_DIR:-}" ] && { [ ! -r "$GH_CONFIG_DIR" ] || [ ! -x "$GH_CONFIG_DIR" ] || { [ -e "$GH_CONFIG_DIR/config.yml" ] && [ ! -r "$GH_CONFIG_DIR/config.yml" ]; }; }; then
        mkdir -p -- "$INFRA_CACHE/gh-config" && GH_CONFIG_DIR="$INFRA_CACHE/gh-config" && export GH_CONFIG_DIR || return 2  # MUTANT-ANCHOR: m55
    fi
    local rl_out rl_err rl_st
    rl_err="$INFRA_CACHE/rate_limit.err"
    # MUTANT-ANCHOR: m54
    rl_out="$(GH_TOKEN="$INFRA_TOKEN" gh api -i rate_limit 2> "$rl_err")" || true  # MUTANT-ANCHOR: m43
    rl_st="$(printf '%s\n' "$rl_out" | awk 'NR == 1 { print $2; exit }')"
    read -r lim rem <<< "$(printf '%s\n' "$rl_out" | awk 'f { print } /^\r?$/ { f = 1 }' | jq -r '"\(.resources.core.limit) \(.resources.core.remaining)"' 2>/dev/null)"
    case "$lim:$rem" in *[!0-9:]*|:*|*:) printf 'not_measured: rate_limit unreadable (HTTP %s: %s)\n' "${rl_st:-none}" "$(head -c 160 -- "$rl_err" | tr '\n' ' ')" >&2; return 2 ;; esac
    # MUTANT-ANCHOR: m31
    fl=$((lim / 5)); [ "$fl" -le "$RATE_FLOOR" ] || fl=$RATE_FLOOR  # MUTANT-ANCHOR: m30
    [ "$rem" -ge "$fl" ] || { echo "not_measured: core remaining $rem under $fl" >&2; return 2; }  # MUTANT-ANCHOR: m29
    local INFRA_DIAG="$INFRA_CACHE/diag.tsv"
    : > "$INFRA_DIAG" || return 2
    rows="$(infra_rows "" infra_gh)" || { echo "not_measured: paiml/infra clean-room runs were not read" >&2; return 2; }  # MUTANT-ANCHOR: m26
    # PMAT-6676 / #7374: say what was read, so a pick of "0 commits" names which runs and why (run attempt status conclusion tested_sha reason)
    printf 'measured-cpu: read %s infra run(s), %s tested a commit\n' "$(awk 'NF >= 6 { n++ } END { print n + 0 }' "$INFRA_DIAG")" \
        "$(printf '%s\n' "$rows" | awk -F '\t' 'NF >= 5 && $5 ~ /^[0-9a-f]{40}$/ && !s[$5]++ { n++ } END { print n + 0 }')" >&2
    awk -F '\t' 'NF >= 6 { printf "measured-cpu:   run %s attempt %s %s/%s tested %s (%s)\n", $1, $2, $3, $4, substr($5, 1, 12), $6 }' "$INFRA_DIAG" >&2  # MUTANT-ANCHOR: m56
    while read -r sha; do
        [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || continue
        v="$(printf '%s\n' "$rows" | judge_cpu "$sha")"
        case "${v%%"$TAB"*}" in
            green|red) tsv "$sha" "${v%%"$TAB"*}" "$(printf '%s\n' "$rows" | awk -F '\t' -v s="$sha" '$5 == s { print $1; exit }')" ;;  # MUTANT-ANCHOR: m32
        esac
    done < <(printf '%s\n' "$rows" | awk -F '\t' 'NF >= 5 && !seen[$5]++ { print $5 }')  # MUTANT-ANCHOR: m45
}

# assert_head REF -> 0 when this checkout's HEAD is REF, a 40-hex sha; prints the tested-sha record. A lane job runs it
# before anything else, so a lane job that ran on any other commit fails (nightly_train.sh reads a lane on C only
# from a job whose assert step passed).
assert_head() {
    local ref=${1:-} head
    [[ "$ref" =~ ^[0-9a-f]{40}$ ]] || { printf '%s: assert-head: "%s" is not a 40-hex sha\n' "$PROG" "$ref" >&2; return 1; }  # MUTANT-ANCHOR: m47
    head="$(git rev-parse --verify -q HEAD 2>/dev/null)" || { printf '%s: assert-head: no HEAD here\n' "$PROG" >&2; return 1; }
    [ "$head" = "$ref" ] || { printf '%s: assert-head: HEAD is %s, not %s\n' "$PROG" "$head" "$ref" >&2; return 1; }  # MUTANT-ANCHOR: m33
    printf 'tested-sha: %s\n' "$head"
}

measure_dryrun() {
    local root=$1 main reg rc=-
    [ -f "$root/Cargo.toml" ] || { printf 'not_measured\t%s has no Cargo.toml\n' "$root"; return; }
    main="$(cargo metadata --no-deps --format-version 1 --manifest-path "$root/Cargo.toml" 2>/dev/null \
        | jq -r '[.packages[] | select(.name == "aprender") | .version][0] // empty')"
    reg="$(curl -fsSL --max-time 60 "$INDEX_URL" 2>/dev/null | registry_newest)"
    if is_bumped "$main" "$reg"; then
        bash "$HERE/rc_publish_gate.sh" --verify "$root" >&2; rc=$?
        # a receipt, never a stop: which crates the tree is ahead of crates.io on
        (cd -- "$root" && timeout 300 bash "$SCRIPTS/cascade-publish.sh" --check) 2>&1 | tail -n 20 >&2
    fi
    judge_dryrun "$rc" "$main" "$reg"
}

measure() {
    local lane=${1:-} line
    [[ "${LANES_CALLER:-}" =~ ^[A-Za-z0-9._-]*$ ]] || caller_error "LANES_CALLER '${LANES_CALLER:-}' is not a caller job name"  # MUTANT-ANCHOR: m49
    case "$lane" in
        cleanroom-gpu) line="$(measure_jobs "$(called "$GPU_PREFIX")" "$GPU_ENV")" ;;
        assets) line="$(measure_jobs "$(called "$ASSETS_PREFIX")" "$ASSETS_ENV")" ;;
        cleanroom-cpu)
            [[ "${LANES_REF:-}" =~ ^[0-9a-f]{40}$ ]] || caller_error "LANES_REF is not a 40-hex sha (the workflow passes inputs.ref || github.sha)"  # MUTANT-ANCHOR: m48
            line="$(measure_cpu "$LANES_REF")" ;;
        publish-dryrun)
            [ -n "${2:-}" ] || caller_error "measure publish-dryrun ROOT"
            line="$(measure_dryrun "$2")" ;;
        *) caller_error "unknown lane '$lane' (cleanroom-gpu | cleanroom-cpu | publish-dryrun | assets)" ;;
    esac
    emit "$lane" <<< "$line"
}

# night_asserts WORKFLOW -> 0 when every job a night lane of the train is read from says which commit it checked out:
# the train counts a job of nightly.yml by that step only, never by its run's head, so a job without it is never measured.
night_asserts() {
    local wf=$1 j b bad=""
    for j in deep-doctests deep-nodefault examples build deep-bins-smoke models readiness milestone cleanroom-cpu cleanroom-gpu assets-check assets-verify preflight publish-dryrun; do
        b="$(job_block "$wf" "$j")"
        { grep -qE '^      - name: Assert HEAD is \$\{\{ .+ \}\}$' <<< "$b" && grep -qF 'release_lanes.sh assert-head "$REF"' <<< "$b"; } || bad="$bad $j"
    done
    [ -z "$bad" ] || { printf 'no step that says what it checked out:%s' "$bad"; return 1; }
    printf 'every night lane job says what it checked out'
}

# wiring WORKFLOW -> 0 when every wired lane has its two jobs: a measure job that runs this script for the lane,
# and a lane job named exactly the lane, gated on the measure job's green/red, that exits 0 only on green. The
# train matches job NAMES, so a renamed job is a lane that reads not_measured forever, and a lane job that ran on
# not_measured would turn it into a pass.
# Every job measures at C (THE LANES): both jobs of a lane check out `needs.pick.outputs.c` and need the pick, the lane job asserts
# its HEAD in a step named for C before anything else, the cpu read gets C as LANES_REF and the gpu judge its caller
# as LANES_CALLER. Only the pick job reads github.sha, as a dispatch's C; it is never C on the schedule or in a called run
# (#5082). The pick passes inputs.ref, github.event_name and github.sha to lanes_pick_c.sh, which decides.
wiring() {
    local wf=$1 lane b j rest bad="" n=0 at='\$\{\{ needs\.pick\.outputs\.c \}\}'
    [ -f "$wf" ] || { printf '%s is missing' "$wf"; return 1; }
    for lane in $WIRED_LANES; do
        n=$((n + 1))
        grep -qE "^    name: $lane\$" "$wf" || bad="$bad $lane(name)"  # MUTANT-ANCHOR: m14
        grep -qE "^    if: always\(\) && (.* && )?contains\(fromJSON\('\[\"green\",\"red\"\]'\), needs\.measure-$lane\.outputs\.verdict\)\$" "$wf" || bad="$bad $lane(if)"  # MUTANT-ANCHOR: m12
        grep -qE "^        run: bash scripts/release/release_lanes.sh measure $lane( |\$)" "$wf" || bad="$bad $lane(measure)"
        b="$(job_block "$wf" "$lane")"
        grep -qE "^          ref: $at\$" <<< "$b" || bad="$bad $lane(checkout-at-C)"  # MUTANT-ANCHOR: m36
        { grep -qE "^      - name: Assert HEAD is $at\$" <<< "$b" && grep -qE "^          REF: $at\$" <<< "$b" \
            && grep -qE '^        run: bash scripts/release/release_lanes\.sh assert-head "\$REF"$' <<< "$b"; } || bad="$bad $lane(assert-head)"  # MUTANT-ANCHOR: m35
        grep -qE "^          ref: $at\$" <<< "$(job_block "$wf" "measure-$lane")" || bad="$bad measure-$lane(checkout-at-C)"  # MUTANT-ANCHOR: m37
    done
    rest="$(for rj in case-table b2-gpu-at-c measure-cleanroom-gpu cleanroom-gpu measure-cleanroom-cpu cleanroom-cpu measure-publish-dryrun publish-dryrun; do job_block "$wf" "$rj"; done)"   # every lanes job but the pick  # MUTANT-ANCHOR: m52
    [ "$(grep -cE '^      - uses: actions/checkout@' <<< "$rest")" -eq "$(grep -cE "^          ref: $at\$" <<< "$rest")" ] || bad="$bad checkout-at-C"  # MUTANT-ANCHOR: m38
    grep -qE "^      ref: $at\$" <<< "$(job_block "$wf" b2-gpu-at-c)" || bad="$bad b2-gpu-at-c(ref)"  # MUTANT-ANCHOR: m40
    grep -qE "^          LANES_REF: $at\$" <<< "$(job_block "$wf" measure-cleanroom-cpu)" || bad="$bad cleanroom-cpu(LANES_REF)"  # MUTANT-ANCHOR: m41
    grep -qE '^          LANES_CALLER: \$\{\{ (inputs\.caller|'\'''\'') \}\}$' <<< "$(job_block "$wf" measure-cleanroom-gpu)" || bad="$bad cleanroom-gpu(LANES_CALLER)"  # MUTANT-ANCHOR: m42
    ! grep -qE 'github\.sha|GITHUB_SHA' <<< "$(sed -E "/^ *#/d; s/$at//g" <<< "$rest")" || bad="$bad caller-sha"  # MUTANT-ANCHOR: m39
    # the pick (#5082): a caller's ref, else tonight's nightly.yml commit on the schedule, else (a dispatch) github.sha
    b="$(job_block "$wf" pick)"
    { grep -qE '^          REF: \$\{\{ (inputs\.ref|needs\.rehearsal-pick\.outputs\.c) \}\}$' <<< "$b" && grep -qE '^          EVENT: \$\{\{ github\.event_name \}\}$' <<< "$b" \
        && grep -qE '^          SHA: \$\{\{ github\.sha \}\}$' <<< "$b" && grep -qE '^      c: \$\{\{ steps\.c\.outputs\.c \}\}$' <<< "$b" \
        && grep -qF 'c="$(bash scripts/release/lanes_pick_c.sh c "$GITHUB_REPOSITORY" "$REF" "$EVENT" "$SHA")" || exit 1' <<< "$b"; } || bad="$bad pick"  # MUTANT-ANCHOR: m50
    # a job that reads C without needing the pick reads an empty C, and an empty checkout ref is github.sha
    for j in $(awk '/^jobs:/ { f = 1; next } f && /^  [a-z0-9-]+:$/ { sub(/:$/, ""); print $1 }' "$wf"); do
        [ "$j" != pick ] || continue
        b="$(job_block "$wf" "$j")"
        grep -qE "$at" <<< "$b" || continue
        grep -qE '^    needs: (pick|\[pick(, [a-z0-9-]+)*\])$' <<< "$b" || bad="$bad $j(needs-pick)"  # MUTANT-ANCHOR: m51
    done
    [ "$(grep -cE '^      - run: test "\$VERDICT" = green$' "$wf")" -eq "$n" ] || bad="$bad exit(green-only)"  # MUTANT-ANCHOR: m13
    if [ -n "$bad" ]; then printf 'miswired:%s' "$bad"; return 1; fi
    printf '%s lanes' "$n"
}

# job_block WORKFLOW JOB -> the lines of job JOB, from `  JOB:` to the next job
job_block() {
    awk -v j="  $2:" '$0 == j { f = 1; next } f && /^  [^ #]/ { exit } f' "$1"
}

# ---------------------------------------------------------------- the case table ---------------------------------
# fx_job NAME STATUS CONCLUSION [STEP:CONCLUSION]... -> one job object ("-" conclusion = null, still running)
fx_job() {
    local name=$1 st=$2 con=$3 s steps='[]'; shift 3
    for s in "$@"; do steps="$(jq -c --arg n "${s%:*}" --arg c "${s##*:}" '. + [{name: $n, conclusion: $c}]' <<< "$steps")"; done
    jq -cn --arg n "$name" --arg s "$st" --arg c "$con" --argjson st "$steps" \
        '{name: $n, status: $s, conclusion: (if $c == "-" then null else $c end), steps: $st}'
}
fx_run() { jq -cs '{jobs: .}'; }
# fxgit ARG... -> git with no inherited repository: a self-test run from a hook must never touch the real one
fxgit() { env -u GIT_DIR -u GIT_WORK_TREE -u GIT_INDEX_FILE -u GIT_COMMON_DIR -u GIT_OBJECT_DIRECTORY git "$@"; }

# rl_rows_b1: the rehearsal's rows (B1 Q1, Q3). The measured-commits reader against a fixture gh, the lane job's HEAD
# assert against a fixture repo, and the caller prefix. Called by self_test, inside it (its ok, broke, tmp, c, d, g, gt).
rl_rows_b1() {
    local e h fg rc want
    exact() {   # exact NAME WANT-RC WANT-STDOUT -- CMD... : CMD exits WANT-RC and prints exactly WANT-STDOUT
        local name=$1 wrc=$2 wout=$3; shift 4
        o="$("$@" 2>/dev/null)"; rc=$?
        if [ "$rc" != "$wrc" ]; then broke "$name" "want exit $wrc, got $rc: $(printf '%s' "$o" | tr '\t\n' '^|')"
        elif [ "$o" != "$wout" ]; then broke "$name" "printed: $(printf '%s' "$o" | tr '\t\n' '^|')"
        else ok "$name" "exit $rc"; fi
    }
    fgh() {     # fgh DIR PATH STATUS [BODY] : the fixture gh answers PATH with STATUS, and BODY on a 200
        local k; k="$1/$(printf '%s' "$2" | tr -c 'A-Za-z0-9._-' '_')"
        printf '%s\n' "$3" > "$k.status"; printf '%s\n' "${4:-}" > "$k.body"
    }
    infra() {   # infra DIR RUN JOB STATUS CONCLUSION : run RUN's clean-room (aprender) job JOB, its commit assert passed
        fgh "$1" "repos/$INFRA_REPO/actions/runs/$2/jobs?per_page=100" 200 "$(jq -cn --argjson id "$3" --arg s "$4" --arg c "$5" \
            --arg n "$INFRA_JOB" --arg a "$INFRA_ASSERT" '{jobs: [{id: $id, name: $n, status: $s, conclusion: (if $c == "-" then null else $c end),
             steps: [{name: $a, status: "completed", conclusion: "success"}]}]}')"
    }
    runs() {
        local sched=${4:-'{"workflow_runs":[]}'}
        fgh "$1" "repos/$INFRA_REPO/actions/workflows/$INFRA_WORKFLOW/runs?per_page=$INFRA_RUNS" "$2" "${3:-}"
        fgh "$1" "repos/$INFRA_REPO/actions/workflows/$INFRA_WORKFLOW/runs?event=schedule&per_page=$INFRA_SCHED_RUNS" "$2" "$sched"
    }
    logs() { fgh "$1" "repos/$INFRA_REPO/actions/jobs/$2/logs" "$3" "${4:+2026-10-08T02:28:41Z     tested-sha: $4}"; }
    cpu() {     # cpu FIXTURE CACHE : measured-cpu against the fixture gh
        env -u GITHUB_OUTPUT -u GH_TOKEN PATH="$tmp/ghbin:$PATH" FGH="$1" INFRA_TOKEN=fixture-infra-token bash "$SCRIPT_PATH" measured-cpu --cache "$2"
    }
    fx_get() {  # fx_get PATH : infra_rows' getter over FGH_DIR, as a read that fails on any status but 200
        local k; k="$FGH_DIR/$(printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_')"
        [ "$(cat -- "$k.status" 2>/dev/null)" = 200 ] && cat -- "$k.body"
    }
    in_dir() { (cd -- "$1" && env -u GIT_DIR -u GIT_WORK_TREE -u GIT_INDEX_FILE -u GIT_COMMON_DIR "${@:2}"); }
    mkdir -p "$tmp/ghbin" "$tmp/fa" "$tmp/fb" "$tmp/fc" "$tmp/jobsbin"
    cat > "$tmp/ghbin/gh" <<'FAKE'
#!/usr/bin/env bash
# the self-test's gh, for INFRA_TOKEN only. `api rate_limit` prints $FGH/rate. `api -i [-H 'If-None-Match: E'] PATH`
# answers $FGH/<key>.status (404 when absent), and on a 200 the Etag "<key>" and $FGH/<key>.body; a request whose E is
# that Etag gets a 304, and every request does while $FGH/all304 exists. Each request is logged to $FGH/calls.
[ "${GH_TOKEN:-}" = fixture-infra-token ] || exit 4
[ "${1:-}" = api ] || exit 9
shift
if [ -n "${GH_CONFIG_DIR:-}" ] && { [ ! -r "$GH_CONFIG_DIR" ] || [ ! -x "$GH_CONFIG_DIR" ]; }; then
    echo "warning: failed to load config: open $GH_CONFIG_DIR/config.yml: permission denied" >&2; exit 1
fi
if [ "${1:-}" = -i ] && [ "${2:-}" = rate_limit ]; then
    # `api -i rate_limit`: HTTP head, blank line, JSON body. $FGH/rate is "LIMIT REMAINING"; $FGH/rate.status makes it a refusal (gh exits 1)
    [ -f "$FGH/rate" ] || exit 1
    if [ -f "$FGH/rate.status" ]; then
        printf 'HTTP/2.0 %s Refused\r\ncontent-type: application/json\r\n\r\n{"message":"Bad credentials"}\n' "$(cat -- "$FGH/rate.status")"
        printf 'gh: Bad credentials (HTTP %s)\n' "$(cat -- "$FGH/rate.status")" >&2; exit 1
    fi
    read -r l r < "$FGH/rate"
    printf 'HTTP/2.0 200 OK\r\ncontent-type: application/json\r\n\r\n{"resources":{"core":{"limit":%s,"remaining":%s}}}\n' "$l" "$r"; exit 0
fi
inm="" path=""
while [ $# -gt 0 ]; do
    case $1 in
        -i) shift ;;
        -H) case $2 in If-None-Match:*) inm=${2#If-None-Match: } ;; esac; shift 2 ;;
        *) path=$1; shift ;;
    esac
done
k=$(printf '%s' "$path" | tr -c 'A-Za-z0-9._-' '_')
printf '%s %s\n' "$k" "${inm:--}" >> "$FGH/calls"
case "$path" in
    */logs)
        printf 'HTTP/2.0 200 OK\r\nContent-Type: text/plain\r\n\r\n'
        printf 'the response contains terminal escape sequences; pass --allow-escape-sequences to output it anyway\n' >&2
        exit 1 ;;
esac
st=$(cat -- "$FGH/$k.status" 2>/dev/null) || st=404
if [ -f "$FGH/all304" ] || { [ "$st" = 200 ] && [ "$inm" = "\"$k\"" ]; }; then printf 'HTTP/2.0 304 Not Modified\r\n\r\n'; exit 1; fi
printf 'HTTP/2.0 %s X\r\nEtag: "%s"\r\nContent-Type: application/json\r\n\r\n' "$st" "$k"
[ "$st" = 200 ] || exit 1
if [ -f "$FGH/$k.rc" ]; then
    [ ! -f "$FGH/$k.err" ] || cat -- "$FGH/$k.err" >&2
    exit "$(cat -- "$FGH/$k.rc")"
fi
cat -- "$FGH/$k.body"
FAKE
    chmod +x "$tmp/ghbin/gh"
    cat > "$tmp/ghbin/curl" <<'FAKECURL'
#!/usr/bin/env bash
# the self-test's curl for infra_curl (*/logs). Checks Authorization header comes via -H @<file> (not argv) and matches fixture-infra-token.
auth="" url=""
while [ $# -gt 0 ]; do
    case $1 in
        -H) case $2 in
                @*) auth="$(cat -- "${2#@}" 2>/dev/null || true)" ;;
                Authorization:*) exit 5 ;;
            esac; shift 2 ;;
        --max-time) shift 2 ;;
        -*) shift ;;
        *) url=$1; shift ;;
    esac
done
[ "$auth" = "Authorization: Bearer fixture-infra-token" ] || exit 4
path="${url#https://api.github.com/}"
k=$(printf '%s' "$path" | tr -c 'A-Za-z0-9._-' '_')
st=$(cat -- "$FGH/$k.status" 2>/dev/null) || st=404
if [ "$st" != 200 ]; then printf 'curl: (22) The requested URL returned error: %s\n' "$st" >&2; exit 22; fi
cat -- "$FGH/$k.body"
FAKECURL
    chmod +x "$tmp/ghbin/curl"
    # fixture a: four runs, newest first. 40 still running (no log), 30 tested d and failed, 25 tested e and was cancelled,
    # 20 tested c and passed at attempt 1. The measured commits are d (red) and c (green); e and the running one are not.
    e=1111111111111111111111111111111111111111
    fg="$tmp/fa"
    printf '5000 4000\n' > "$fg/rate"
    runs "$fg" 200 '{"workflow_runs":[{"id":40,"run_attempt":1},{"id":30,"run_attempt":1},{"id":25,"run_attempt":1},{"id":20,"run_attempt":1}]}'
    infra "$fg" 40 400 in_progress -; infra "$fg" 30 300 completed failure; infra "$fg" 25 250 completed cancelled; infra "$fg" 20 200 completed success
    logs "$fg" 300 200 "$d"; logs "$fg" 250 200 "$e"; logs "$fg" 200 200 "$c"
    want="$(tsv "$d" red 30; tsv "$c" green 20)"
    exact measured_cpu_lists_each_measured_commit_newest_first 0 "$want" -- cpu "$fg" "$tmp/ca"
    # PMAT-6676: a pick that finds no measured commit must say what it read (4 runs, 3 tested a commit), on stderr
    o="$(cpu "$fg" "$tmp/ca" 2>&1 >/dev/null)"
    case "$o" in
        *"measured-cpu: read 4 infra run(s), 3 tested a commit"*"run 30 attempt 1 completed/failure tested ${d:0:12}"*) ok measured_cpu_says_what_it_read "$o" ;;
        *) broke measured_cpu_says_what_it_read "stderr: ${o:0:160}" ;;
    esac
    : > "$fg/calls"
    exact measured_cpu_second_read_is_the_same_read 0 "$want" -- cpu "$fg" "$tmp/ca"
    if [ "$(grep -c '' "$fg/calls")" -gt 0 ] && ! grep -q ' -$' "$fg/calls"; then ok measured_cpu_resends_every_cached_etag "$(grep -c '' "$fg/calls") reads"
    else broke measured_cpu_resends_every_cached_etag "calls: $(tr '\n' '|' < "$fg/calls")"; fi
    : > "$fg/all304"
    exact measured_cpu_a_304_with_nothing_cached_is_not_measured 2 "" -- cpu "$fg" "$tmp/cb"
    rm -f -- "$fg/all304"
    runs "$fg" 403
    exact measured_cpu_a_refused_read_is_not_measured_cache_or_not 2 "" -- cpu "$fg" "$tmp/ca"
    o="$(cpu "$fg" "$tmp/ca" 2>&1 >/dev/null)"
    case "$o" in *"infra_gh: GET "*" -> HTTP 403"*) ok measured_cpu_a_refused_read_names_its_status "HTTP 403 on stderr" ;;
        *) broke measured_cpu_a_refused_read_names_its_status "stderr: ${o:0:200}" ;; esac
    runs "$fg" 200 '{"workflow_runs":[{"id":40,"run_attempt":1},{"id":30,"run_attempt":1},{"id":25,"run_attempt":1},{"id":20,"run_attempt":1}]}'
    logs "$fg" 250 502
    exact measured_cpu_a_failed_log_read_is_not_measured 2 "" -- cpu "$fg" "$tmp/cc"
    if FGH_DIR=$fg infra_rows "$c" fx_get > /dev/null; then broke infra_rows_a_failed_log_read_fails_the_read "read as a run that tested nothing"
    else ok infra_rows_a_failed_log_read_fails_the_read "rc 1"; fi
    logs "$fg" 250 200 "$e"
    o="$(FGH_DIR=$fg infra_rows "$d" fx_get | cut -f1 | tr '\n' ' ')"
    if [ "$o" = "40 30 " ]; then ok infra_rows_stops_at_the_run_on_c "$o"; else broke infra_rows_stops_at_the_run_on_c "rows: $o"; fi
    infra "$fg" 25 250 completed cancelled; fgh "$fg" "repos/$INFRA_REPO/actions/runs/25/jobs?per_page=100" 500
    exact measured_cpu_a_failed_jobs_read_is_not_measured 2 "" -- cpu "$fg" "$tmp/cd"
    infra "$fg" 25 250 completed cancelled
    printf '5000 999\n' > "$fg/rate"
    exact measured_cpu_under_the_floor_is_not_measured 2 "" -- cpu "$fg" "$tmp/ce"
    printf '15000 1000\n' > "$fg/rate"
    exact measured_cpu_floor_is_capped_at_1000 0 "$want" -- cpu "$fg" "$tmp/cm"
    printf '1000 250\n' > "$fg/rate"
    exact measured_cpu_floor_is_a_fifth_of_a_small_limit 0 "$want" -- cpu "$fg" "$tmp/cf"
    printf '1000 199\n' > "$fg/rate"
    exact measured_cpu_floor_holds_on_a_small_limit 2 "" -- cpu "$fg" "$tmp/cg"
    rm -f -- "$fg/rate"
    exact measured_cpu_unreadable_rate_limit_is_not_measured 2 "" -- cpu "$fg" "$tmp/ch"
    printf '5000 4000\n' > "$fg/rate"; printf '401\n' > "$fg/rate.status"
    exact measured_cpu_a_refused_rate_limit_is_not_measured 2 "" -- cpu "$fg" "$tmp/cn"
    o="$(cpu "$fg" "$tmp/cn" 2>&1 >/dev/null)"
    case "$o" in *"rate_limit unreadable (HTTP 401: gh: Bad credentials"*) ok measured_cpu_a_refused_rate_limit_names_its_status "HTTP 401 and gh's own words on stderr" ;;
        *) broke measured_cpu_a_refused_rate_limit_names_its_status "stderr: ${o:0:200}" ;; esac
    case "$o" in *fixture-infra-token*) broke measured_cpu_a_refused_rate_limit_never_prints_the_token "token on stderr" ;;
        *) ok measured_cpu_a_refused_rate_limit_never_prints_the_token "token absent" ;; esac
    rm -f -- "${fg:?}/rate.status"
    printf '5000 4000\n' > "$fg/rate"
    if [ "$(id -u)" -eq 0 ]; then ok measured_cpu_survives_an_unreadable_gh_config_dir "skipped: root reads everything"
    else
        mkdir -p -- "$tmp/cfgdenied" && chmod 000 "$tmp/cfgdenied"
        exact measured_cpu_survives_an_unreadable_gh_config_dir 0 "$want" -- env GH_CONFIG_DIR="$tmp/cfgdenied" PATH="$tmp/ghbin:$PATH" FGH="$fg" INFRA_TOKEN=fixture-infra-token bash "$SCRIPT_PATH" measured-cpu --cache "$tmp/cz"
        chmod 700 "$tmp/cfgdenied"
    fi
    exact measured_cpu_without_a_token_is_not_measured 2 "" -- env -u INFRA_TOKEN PATH="$tmp/ghbin:$PATH" FGH="$fg" bash "$SCRIPT_PATH" measured-cpu --cache "$tmp/ci"
    exact measured_cpu_needs_its_cache 3 "" -- bash "$SCRIPT_PATH" measured-cpu
    # fixture b: c tested twice, the newest run (green) decides and c is listed once
    printf '5000 4000\n' > "$tmp/fb/rate"
    runs "$tmp/fb" 200 '{"workflow_runs":[{"id":30,"run_attempt":1},{"id":20,"run_attempt":1}]}'
    infra "$tmp/fb" 30 300 completed success; infra "$tmp/fb" 20 200 completed failure
    logs "$tmp/fb" 300 200 "$c"; logs "$tmp/fb" 200 200 "$c"
    exact measured_cpu_lists_a_commit_once_as_its_newest_run_judged_it 0 "$(tsv "$c" green 30)" -- cpu "$tmp/fb" "$tmp/cj"
    o="$(cpu "$tmp/fb" "$tmp/cj" 2>&1 >/dev/null)"
    case "$o" in *"read 2 infra run(s), 1 tested a commit"*) ok measured_cpu_counts_a_twice_tested_commit_once "1 of 2" ;;
        *) broke measured_cpu_counts_a_twice_tested_commit_once "stderr: ${o:0:160}" ;; esac
    # fixture c: an empty run list is a read that found none; a body that is no run list is a failed read
    printf '5000 4000\n' > "$tmp/fc/rate"
    runs "$tmp/fc" 200 '{"workflow_runs":[]}'
    exact measured_cpu_no_runs_is_a_measured_none 0 "" -- cpu "$tmp/fc" "$tmp/ck"
    runs "$tmp/fc" 200 '{"message":"Not Found"}'
    exact measured_cpu_a_body_that_is_no_run_list_is_not_measured 2 "" -- cpu "$tmp/fc" "$tmp/cl"
    # #7374: diagnostic why per-run tested ? happened: (a) missing job or non-passing assert, (b) log cap, (c) empty/no-sha log
    mkdir -p "$tmp/fd" "$tmp/fe" "$tmp/ff"
    # fixture d (a): run 51 has no clean-room (aprender) job; run 52 has assert=absent/-; run 53 has assert=completed/failure (no /logs read)
    printf '5000 4000\n' > "$tmp/fd/rate"
    runs "$tmp/fd" 200 '{"workflow_runs":[{"id":51,"run_attempt":1},{"id":52,"run_attempt":1},{"id":53,"run_attempt":1}]}'
    fgh "$tmp/fd" "repos/$INFRA_REPO/actions/runs/51/jobs?per_page=100" 200 '{"jobs":[{"id":510,"name":"clean-room (trueno)","status":"completed","conclusion":"success","steps":[]}]}'
    fgh "$tmp/fd" "repos/$INFRA_REPO/actions/runs/52/jobs?per_page=100" 200 "$(jq -cn --arg n "$INFRA_JOB" '{jobs:[{id:520,name:$n,status:"completed",conclusion:"success",steps:[]}]}')"
    fgh "$tmp/fd" "repos/$INFRA_REPO/actions/runs/53/jobs?per_page=100" 200 "$(jq -cn --arg n "$INFRA_JOB" --arg a "$INFRA_ASSERT" '{jobs:[{id:530,name:$n,status:"completed",conclusion:"failure",steps:[{name:$a,status:"completed",conclusion:"failure"}]}]}')"
    exact measured_cpu_diag_a_unproved_is_empty_stdout 0 "" -- cpu "$tmp/fd" "$tmp/co"
    o="$(cpu "$tmp/fd" "$tmp/co" 2>&1 >/dev/null)"
    case "$o" in
        *"run 51 attempt 1 absent/- tested ? (no job 'clean-room (aprender)'"*) ok measured_cpu_diag_a_missing_job "run 51 absent/-" ;;
        *) broke measured_cpu_diag_a_missing_job "stderr: ${o:0:200}" ;;
    esac
    case "$o" in
        *"run 52 attempt 1 completed/success tested ? (assert=absent/- log=not_fetched)"*) ok measured_cpu_diag_a_missing_assert "run 52 assert=absent/-" ;;
        *) broke measured_cpu_diag_a_missing_assert "stderr: ${o:0:200}" ;;
    esac
    case "$o" in
        *"run 53 attempt 1 completed/failure tested ? (assert=completed/failure log=not_fetched)"*) ok measured_cpu_diag_a_failed_assert "run 53 assert=completed/failure" ;;
        *) broke measured_cpu_diag_a_failed_assert "stderr: ${o:0:200}" ;;
    esac
    # fixture e (b): INFRA_MAX_LOGS + 1 runs all with passed assert; INFRA_MAX_LOGS caps log reads so the oldest hits log cap
    printf '5000 4000\n' > "$tmp/fe/rate"
    local ej="" ei oldest=601
    for ei in $(seq $((600 + INFRA_MAX_LOGS + 1)) -1 "$oldest"); do
        ej="$ej${ej:+,}{\"id\":$ei,\"run_attempt\":1}"
        infra "$tmp/fe" "$ei" "$((ei * 10))" completed success
        [ "$ei" -eq "$oldest" ] || logs "$tmp/fe" "$((ei * 10))" 200 "$d"
    done
    runs "$tmp/fe" 200 "{\"workflow_runs\":[$ej]}"
    exact measured_cpu_diag_b_capped_reads_max_logs 0 "$(tsv "$d" green $((600 + INFRA_MAX_LOGS + 1)))" -- cpu "$tmp/fe" "$tmp/cp"
    o="$(cpu "$tmp/fe" "$tmp/cp" 2>&1 >/dev/null)"
    case "$o" in
        *"run 601 attempt 1 completed/success tested ? (assert=completed/success log cap reached $INFRA_MAX_LOGS/$INFRA_MAX_LOGS)"*) ok measured_cpu_diag_b_log_cap_reached "run 601 cap $INFRA_MAX_LOGS/$INFRA_MAX_LOGS" ;;
        *) broke measured_cpu_diag_b_log_cap_reached "stderr: ${o:0:200}" ;;
    esac
    # fixture f1: an asserted job whose log read returns 0B is a FAILED READ (never "tested nothing")
    mkdir -p "$tmp/ff1" "$tmp/ff2" "$tmp/ff3"
    printf '5000 4000\n' > "$tmp/ff1/rate"
    runs "$tmp/ff1" 200 '{"workflow_runs":[{"id":71,"run_attempt":1}]}'
    infra "$tmp/ff1" 71 710 completed success
    logs "$tmp/ff1" 710 200
    exact measured_cpu_diag_c_empty_log_fails_read 2 "" -- cpu "$tmp/ff1" "$tmp/cq1"
    o="$(cpu "$tmp/ff1" "$tmp/cq1" 2>&1 >/dev/null)"
    case "$o" in
        *"run 71 job 710"*"returned 0B (failed read)"*) ok measured_cpu_diag_c_empty_log_names_failure "run 71 0B failed read" ;;
        *) broke measured_cpu_diag_c_empty_log_names_failure "stderr: ${o:0:200}" ;;
    esac
    if FGH_DIR="$tmp/ff1" infra_rows "$c" fx_get >/dev/null 2>&1; then broke infra_rows_empty_log_fails_read "read as tested nothing"
    else ok infra_rows_empty_log_fails_read "rc 1"; fi
    # fixture f2: non-empty log without a tested-sha line is not a failed read, reports log=<N>B no tested-sha line
    printf '5000 4000\n' > "$tmp/ff2/rate"
    runs "$tmp/ff2" 200 '{"workflow_runs":[{"id":72,"run_attempt":1}]}'
    infra "$tmp/ff2" 72 720 completed success
    fgh "$tmp/ff2" "repos/$INFRA_REPO/actions/jobs/720/logs" 200 "<html><body>redirected body</body></html>"
    exact measured_cpu_diag_c_nosh_is_empty_stdout 0 "" -- cpu "$tmp/ff2" "$tmp/cq2"
    o="$(cpu "$tmp/ff2" "$tmp/cq2" 2>&1 >/dev/null)"
    case "$o" in
        *"run 72 attempt 1 completed/success tested ? (assert=completed/success log=41B no tested-sha line)"*) ok measured_cpu_diag_c_no_tested_sha_line "run 72 log=41B no tested-sha line" ;;
        *) broke measured_cpu_diag_c_no_tested_sha_line "stderr: ${o:0:200}" ;;
    esac
    # fixture f3: HTTP 200 from gh api -i with non-zero gh exit (e.g. gh >= 2.108 escape refusal) is a FAILED READ
    printf '5000 4000\n' > "$tmp/ff3/rate"
    runs "$tmp/ff3" 200 '{"workflow_runs":[{"id":73,"run_attempt":1}]}'
    local k73; k73="$tmp/ff3/$(printf '%s' "repos/$INFRA_REPO/actions/workflows/$INFRA_WORKFLOW/runs?per_page=$INFRA_RUNS" | tr -c 'A-Za-z0-9._-' '_')"
    printf '1\n' > "$k73.rc"
    printf 'the response contains terminal escape sequences\n' > "$k73.err"
    exact measured_cpu_gh_200_nonzero_exit_fails_read 2 "" -- cpu "$tmp/ff3" "$tmp/cq3"
    o="$(cpu "$tmp/ff3" "$tmp/cq3" 2>&1 >/dev/null)"
    case "$o" in
        *"HTTP 200 failed (exit 1: the response contains terminal escape sequences"*) ok measured_cpu_gh_200_nonzero_exit_names_cause "HTTP 200 failed (exit 1)" ;;
        *) broke measured_cpu_gh_200_nonzero_exit_names_cause "stderr: ${o:0:200}" ;;
    esac
    # fixture g (#7374): workflow_dispatch burst (>3 logs, >6 runs) must not hide run #5/#6 or older schedule runs
    mkdir -p "$tmp/fg"
    printf '5000 4000\n' > "$tmp/fg/rate"
    runs "$tmp/fg" 200 '{"workflow_runs":[{"id":806,"run_attempt":1},{"id":805,"run_attempt":1},{"id":804,"run_attempt":1},{"id":803,"run_attempt":1},{"id":802,"run_attempt":1},{"id":801,"run_attempt":1}]}' '{"workflow_runs":[{"id":806,"run_attempt":1},{"id":750,"run_attempt":1}]}'
    infra "$tmp/fg" 806 8060 completed success; infra "$tmp/fg" 805 8050 completed success; infra "$tmp/fg" 804 8040 completed success
    infra "$tmp/fg" 803 8030 completed success; infra "$tmp/fg" 802 8020 completed success; infra "$tmp/fg" 801 8010 completed success
    infra "$tmp/fg" 750 7500 completed success
    logs "$tmp/fg" 8060 200 "$e"; logs "$tmp/fg" 8050 200 "$e"; logs "$tmp/fg" 8040 200 "$e"
    logs "$tmp/fg" 8030 200 "$e"; logs "$tmp/fg" 8020 200 "$d"; logs "$tmp/fg" 8010 200 "$e"
    logs "$tmp/fg" 7500 200 "$c"
    exact measured_cpu_reads_past_dispatches_and_finds_schedule_run 0 "$(tsv "$e" green 806; tsv "$d" green 802; tsv "$c" green 750)" -- cpu "$tmp/fg" "$tmp/cr"
    o="$(cpu "$tmp/fg" "$tmp/cr" 2>&1 >/dev/null)"
    case "$o" in *"log cap reached"*) broke measured_cpu_no_log_cap_in_normal_window "stderr: ${o:0:200}" ;;
        *) ok measured_cpu_no_log_cap_in_normal_window "7 runs, 0 capped" ;; esac
    # assert-head, in a fixture repo (one empty commit, made without a hook) and in a repo with no commit
    fxgit init -q "$tmp/repo" && fxgit init -q "$tmp/empty"
    h="$(fxgit -C "$tmp/repo" mktree < /dev/null)" \
        && h="$(GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@invalid GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@invalid \
                fxgit -C "$tmp/repo" commit-tree "$h" -m fixture)" && fxgit -C "$tmp/repo" update-ref HEAD "$h" || h=""
    exact assert_head_passes_on_its_own_commit 0 "tested-sha: $h" -- in_dir "$tmp/repo" bash "$SCRIPT_PATH" assert-head "$h"
    exact assert_head_fails_on_another_commit 1 "" -- in_dir "$tmp/repo" bash "$SCRIPT_PATH" assert-head "$c"
    exact assert_head_refuses_a_ref_name 1 "" -- in_dir "$tmp/repo" bash "$SCRIPT_PATH" assert-head HEAD
    says assert_head_names_a_ref_that_is_not_a_sha "is not a 40-hex sha" -- in_dir "$tmp/repo" bash "$SCRIPT_PATH" assert-head "${h^^}"
    exact assert_head_fails_with_no_commit 1 "" -- in_dir "$tmp/empty" bash "$SCRIPT_PATH" assert-head "$c"
    # the caller prefix: a called run's jobs are `<caller> / b2-gpu at C / ...`, and only LANES_CALLER finds them
    o="$(LANES_CALLER=lanes called "$GPU_PREFIX")"
    if [ "$o" = "lanes / $GPU_PREFIX" ]; then ok called_puts_the_caller_job_first "$o"; else broke called_puts_the_caller_job_first "got: $o"; fi
    cat > "$tmp/jobsbin/curl" <<'FAKE'
#!/usr/bin/env bash
# the self-test's curl for a run's job list: prints $FCURL, whatever was asked
cat -- "$FCURL"
FAKE
    chmod +x "$tmp/jobsbin/curl"
    fx_job "lanes / $g" completed success "$gt:success" | fx_run > "$tmp/called.json"
    gpu() { env -u GITHUB_OUTPUT -u GITHUB_STEP_SUMMARY -u LANES_CALLER PATH="$tmp/jobsbin:$PATH" FCURL="$tmp/called.json" GH_TOKEN=fixture \
                GITHUB_REPOSITORY=o/r GITHUB_RUN_ID=1 "$@" bash "$SCRIPT_PATH" measure cleanroom-gpu; }
    says measure_judges_the_callers_called_jobs "cleanroom-gpu: green" -- gpu LANES_CALLER=lanes
    says measure_without_its_caller_reads_no_called_job "no job named $GPU_PREFIX in this run" -- gpu
    says measure_refuses_a_caller_that_is_not_a_job_name "caller error" -- gpu "LANES_CALLER=lanes / x"
    says measure_cpu_reads_c_from_lanes_ref "cleanroom-cpu: not_measured — no infra read token" -- \
        env -u INFRA_TOKEN -u GITHUB_OUTPUT -u GITHUB_STEP_SUMMARY LANES_REF="$c" bash "$SCRIPT_PATH" measure cleanroom-cpu
    says measure_cpu_refuses_a_ref_that_is_not_a_sha "caller error" -- env -u INFRA_TOKEN LANES_REF=main bash "$SCRIPT_PATH" measure cleanroom-cpu
    says measure_cpu_never_reads_the_callers_sha "caller error" -- env -u INFRA_TOKEN -u LANES_REF GITHUB_SHA="$c" bash "$SCRIPT_PATH" measure cleanroom-cpu
}

self_test() {
    local pass=0 fail=0 o tmp c d g a gt st as
    tmp="$(mktemp -d)" || return 1
    ok() { printf '  ok    %-46s %s\n' "$1" "$2"; pass=$((pass + 1)); }
    broke() { printf '  BROKE %-46s %s\n' "$1" "$2"; fail=$((fail + 1)); }
    row() {   # row NAME WANT-VERDICT NEEDLE -- CMD... : the judge line's first field is WANT and it says NEEDLE
        local name=$1 want=$2 needle=$3; shift 4
        o="$("$@" 2>&1)"
        if [ "${o%%"$TAB"*}" != "$want" ]; then broke "$name" "want $want, got: $o"; return 0; fi
        case "$o" in *"$needle"*) ok "$name" "$want" ;; *) broke "$name" "never said: $needle (got: $o)" ;; esac
    }
    says() {  # says NAME NEEDLE -- CMD... : the printed output carries NEEDLE
        local name=$1 needle=$2; shift 3
        o="$("$@" 2>&1)"
        case "$o" in *"$needle"*) ok "$name" "$needle" ;; *) broke "$name" "never said: $needle (got: $o)" ;; esac
    }
    refused() {   # refused NAME SED-EXPR : wiring() refuses the workflow with SED-EXPR applied
        sed -e "$2" "$WORKFLOW" > "$tmp/wf.yml" 2>/dev/null
        if cmp -s "$WORKFLOW" "$tmp/wf.yml"; then broke "$1" "the fixture edit changed nothing"
        elif o="$(wiring "$tmp/wf.yml")"; then broke "$1" "accepted: $o"
        else ok "$1" refused; fi
    }
    on() { printf '%s\n' "$1" | "${@:2}"; }
    echo "$PROG self-test: case table"
    g="b2-gpu at C / b2-gpu (aprender-gpu, yoga sm_89)"
    a="binary-release dry at C"
    gt='cargo test -p aprender-gpu --lib --features cuda'
    # cleanroom-gpu
    d="$(fx_job "$g" completed success 'Set up job:success' "$gt:success" | fx_run)"
    row gpu_all_success_is_green green "succeeded" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed failure 'A CUDA device is visible:success' "$gt:failure" | fx_run)"
    row gpu_test_step_failure_is_red red "$gt" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed failure 'A CUDA device is visible:success' "$gt:cancelled" | fx_run)"
    row gpu_timeout_inside_the_tests_is_red red "$gt" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed failure 'A CUDA device is visible:failure' "$gt:skipped" | fx_run)"
    row gpu_no_cuda_device_is_not_measured not_measured "precondition" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed failure 'Assert the commit under test:failure' | fx_run)"
    row gpu_other_commit_is_not_measured not_measured "Assert the commit" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed failure 'Run actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1:failure' | fx_run)"
    row gpu_checkout_failure_is_not_measured not_measured "precondition" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed failure 'Set up runner:failure' | fx_run)"
    row gpu_runner_setup_failure_is_not_measured not_measured "Set up runner" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed cancelled "$gt:cancelled" | fx_run)"
    row gpu_cancelled_is_not_measured not_measured "ended cancelled" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed skipped | fx_run)"
    row gpu_skipped_is_not_measured not_measured "ended skipped" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" completed failure 'Set up job:success' | fx_run)"
    row gpu_failure_without_a_step_is_not_measured not_measured "no failed step" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "$g" in_progress - | fx_run)"
    row gpu_in_progress_is_not_measured not_measured "still in_progress" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$(fx_job "cleanroom-gpu" completed success "$gt:success" | fx_run)"
    row gpu_no_called_job_is_not_measured not_measured "no job named" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    row gpu_unparsable_list_is_not_measured not_measured "did not parse" -- on "not json" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    d="$( { fx_job "$g" completed success "$gt:success"
            fx_job "b2-gpu at Cx / b2-gpu (aprender-gpu, yoga sm_89)" completed failure "$gt:failure"; } | fx_run)"
    row gpu_judges_only_its_own_caller_job green "all 1 job(s)" -- on "$d" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    # a called run lists every other job of nightly-gpu.yml as skipped: only b2-gpu is judged, by its full name
    nb() { local j; for j in falsifiers ada-yoga gx10 yoga coverage x86_64-cpu aarch64-cuda-sm121 summary edge story; do fx_job "b2-gpu at C / $j" completed skipped; done; }
    row gpu_skipped_neighbours_do_not_count green "all 1 job(s)" -- on "$( { nb; fx_job "$g" completed success; fx_job "${g}x" completed failure "$gt:failure"; } | fx_run)" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    row gpu_red_beside_skipped_neighbours_is_red red "$gt" -- on "$( { nb; fx_job "$g" completed failure "$gt:failure"; } | fx_run)" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    row gpu_only_skipped_neighbours_is_not_measured not_measured "no job named" -- on "$(nb | fx_run)" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    row gpu_skipped_beside_neighbours_is_not_measured not_measured "$g ended skipped" -- on "$( { nb; fx_job "$g" completed skipped; } | fx_run)" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    row gpu_listed_twice_counts_the_worst red "$gt" -- on "$( { nb; fx_job "$g" completed success; fx_job "$g" completed failure "$gt:failure"; } | fx_run)" judge_jobs "$GPU_PREFIX" "$GPU_ENV"
    if grep -qxF "    name: ${GPU_PREFIX#* / }" <<< "$(job_block "${WORKFLOW%.yml}-gpu.yml" b2-gpu)"; then ok gpu_job_name_is_the_workflows "${GPU_PREFIX#* / }"; else broke gpu_job_name_is_the_workflows "nightly-gpu.yml job b2-gpu has another name"; fi
    # several called jobs (the assets shape): one red outranks a precondition, and the rest are counted
    d="$( { fx_job "$a / pv x86_64-unknown-linux-gnu on yoga" completed success 'Package archive:success'
            fx_job "$a / smoke apr (cpu) on yoga" completed success 'Download, verify checksum, run:success'; } | fx_run)"
    row multi_all_success_is_green green "all 2 job(s)" -- on "$d" judge_jobs "$ASSETS_PREFIX" "$ASSETS_ENV"
    d="$( { fx_job "$a / pv x86_64-unknown-linux-gnu on yoga" completed failure 'Preflight — this box has the tools this job assumes:failure'
            fx_job "$a / smoke apr (cpu) on yoga" completed skipped; } | fx_run)"
    row multi_preflight_env_is_not_measured not_measured "precondition" -- on "$d" judge_jobs "$ASSETS_PREFIX" "$ASSETS_ENV"
    d="$( { fx_job "$a / pv x86_64-unknown-linux-gnu on yoga" completed failure 'Preflight - this box has the tools this job assumes:failure'
            fx_job "$a / apr (cpu) x86_64 on yoga" completed failure 'Build apr:failure'; } | fx_run)"
    row multi_red_outranks_precondition red "Build apr" -- on "$d" judge_jobs "$ASSETS_PREFIX" "$ASSETS_ENV"
    d="$( { fx_job "$a / apr (cpu) x86_64 on yoga" completed timed_out 'Build apr:cancelled'
            fx_job "$a / apr (cuda) x86_64 on yoga" completed failure 'Prove the cuda feature is in the artifact:failure'; } | fx_run)"
    row multi_counts_more_reds red "+1 more" -- on "$d" judge_jobs "$ASSETS_PREFIX" "$ASSETS_ENV"
    d="$( { fx_job "$a / pv x86_64-unknown-linux-gnu on yoga" completed success
            fx_job "$a / smoke apr (cpu) on yoga" completed skipped; } | fx_run)"
    row multi_skipped_job_is_not_measured not_measured "ended skipped" -- on "$d" judge_jobs "$ASSETS_PREFIX" "$ASSETS_ENV"
    # cleanroom-cpu
    c=0123456789abcdef0123456789abcdef01234567
    d=fedcba9876543210fedcba9876543210fedcba98
    row cpu_success_attempt_1_is_green green "attempt 1" -- on "$(tsv 9 1 completed success "$c")" judge_cpu "$c"
    row cpu_retried_green_is_red red "attempt 2" -- on "$(tsv 9 2 completed success "$c")" judge_cpu "$c"
    row cpu_failure_is_red red "failure" -- on "$(tsv 9 1 completed failure "$c")" judge_cpu "$c"
    row cpu_timed_out_is_red red "timed_out" -- on "$(tsv 9 1 completed timed_out "$c")" judge_cpu "$c"
    row cpu_startup_failure_is_red red "startup_failure" -- on "$(tsv 9 1 completed startup_failure "$c")" judge_cpu "$c"
    row cpu_cancelled_is_not_measured not_measured "ended cancelled" -- on "$(tsv 9 1 completed cancelled "$c")" judge_cpu "$c"
    row cpu_other_sha_is_not_measured not_measured "newest tested ${d:0:12}" -- on "$(tsv 9 1 completed success "$d")" judge_cpu "$c"
    row cpu_running_sweep_is_not_measured not_measured "still running" -- on "$(tsv 10 1 in_progress - '?'; tsv 9 1 completed success "$d")" judge_cpu "$c"
    row cpu_newest_row_on_c_decides red "run 10" -- on "$(tsv 10 1 completed failure "$c"; tsv 9 1 completed success "$c")" judge_cpu "$c"
    row cpu_older_run_on_c_is_read green "run 9" -- on "$(tsv 10 1 completed success "$d"; tsv 9 1 completed success "$c")" judge_cpu "$c"
    row cpu_no_rows_is_not_measured not_measured "no finished" -- on "" judge_cpu "$c"
    row cpu_no_token_is_not_measured not_measured "INFRA_ACTIONS_READ" -- env -u INFRA_TOKEN bash "$SCRIPT_PATH" judge-cpu-measure "$c"
    o="$(printf '2026-10-04T02:28:41Z     repo:       aprender\n2026-10-04T02:28:41Z     tested-sha: %s\r\n' "$c" | tested_sha)"
    if [ "$o" = "$c" ]; then ok tested_sha_is_read_from_the_log "${c:0:12}"; else broke tested_sha_is_read_from_the_log "got: $o"; fi
    o="$(printf '2026-10-04T02:28:41Z     tested-sha: %s\n2026-10-04T02:28:42Z     tested-sha: %s\n' "$c" "$c" | tested_sha)"
    if [ "$o" = "$c" ]; then ok tested_sha_repeated_record_is_one "${c:0:12}"; else broke tested_sha_repeated_record_is_one "got: $o"; fi
    o="$(printf '2026-10-04T02:28:41Z     tested-sha: %s\n2026-10-04T02:28:42Z     tested-sha: %s\n' "$c" "$d" | tested_sha)"
    if [ -z "$o" ]; then ok tested_sha_two_commits_prove_none empty; else broke tested_sha_two_commits_prove_none "got: $o"; fi
    o="$(printf '2026-10-04T02:28:41Z     tested-sha: %s\n' "${c:0:12}" | tested_sha)"
    if [ -z "$o" ]; then ok tested_sha_short_sha_proves_none empty; else broke tested_sha_short_sha_proves_none "got: $o"; fi
    o="$(printf '2026-10-04T02:28:41Z     commit:  %s\n2026-10-04T02:28:41Z     tested-sha: %s\n' "${c:0:9}" "$c" | tested_sha)"
    if [ "$o" = "$c" ]; then ok tested_sha_agreeing_legacy_record "${c:0:12}"; else broke tested_sha_agreeing_legacy_record "got: $o"; fi
    o="$(printf '2026-10-04T02:28:41Z     commit:  %s\n2026-10-04T02:28:41Z     tested-sha: %s\n' "${d:0:9}" "$c" | tested_sha)"
    if [ -z "$o" ]; then ok tested_sha_disagreeing_legacy_record_proves_none empty; else broke tested_sha_disagreeing_legacy_record_proves_none "got: $o"; fi
    o="$(printf '2026-10-04T02:28:41Z     commit:  %s\n2026-10-04T02:28:42Z     commit:  %s\n2026-10-04T02:28:42Z     tested-sha: %s\n' "${c:0:9}" "${d:0:9}" "$c" | tested_sha)"
    if [ -z "$o" ]; then ok tested_sha_two_legacy_records_prove_none empty; else broke tested_sha_two_legacy_records_prove_none "got: $o"; fi
    o="$(printf '2026-10-04T02:28:41Z     commit:  %s\n' "${c:0:9}" | tested_sha)"
    if [ -z "$o" ]; then ok tested_sha_legacy_record_alone_proves_none empty; else broke tested_sha_legacy_record_alone_proves_none "got: $o"; fi
    # infra_rows' seams: which job, its commit assert, and whether its log may name a commit
    o="$(jq -cn --arg a "$INFRA_ASSERT" '{jobs: [{id: 7, name: "clean-room (trueno)", status: "completed", conclusion: "success", steps: []},
        {id: 9, name: "clean-room (aprender)", status: "completed", conclusion: "failure",
         steps: [{name: $a, status: "completed", conclusion: "success"}]}]}' | infra_job)"
    if [ "$o" = "9 completed failure completed/success" ]; then ok infra_job_reads_its_job_and_assert "$o"; else broke infra_job_reads_its_job_and_assert "got: $o"; fi
    o="$(jq -cn '{jobs: [{id: 9, name: "clean-room (aprender)", status: "in_progress", conclusion: null, steps: []}]}' | infra_job)"
    if [ "$o" = "9 in_progress - absent/-" ]; then ok infra_job_missing_assert_is_absent "$o"; else broke infra_job_missing_assert_is_absent "got: $o"; fi
    if log_proves completed completed/success; then ok log_proves_after_a_passed_assert yes; else broke log_proves_after_a_passed_assert no; fi
    for o in "completed completed/failure" "completed completed/skipped" "completed absent/-" "in_progress completed/success"; do
        read -r st as <<< "$o"
        if log_proves "$st" "$as"; then broke log_proves_nothing_without_a_passed_assert "accepted: $o"; else ok log_proves_nothing_without_a_passed_assert "$o"; fi
    done
    mkdir -p "$tmp/bin"
    cat > "$tmp/bin/curl" <<'FAKE'
#!/usr/bin/env bash
# the self-test's curl: prints the headers it was handed by file, then its argv
for a in "$@"; do case "$a" in @*) printf 'HDR %s\n' "$(cat "${a#@}")" ;; esac; done
printf 'ARGV %s\n' "$*"
FAKE
    chmod +x "$tmp/bin/curl"
    o="$(PATH="$tmp/bin:$PATH" api https://example.invalid/x fixture-token-41)"
    if [[ "$o" == *"HDR Authorization: Bearer fixture-token-41"* ]] && ! grep -q '^ARGV .*fixture-token-41' <<< "$o"; then
        ok api_keeps_the_token_out_of_argv "header by fd"
    else broke api_keeps_the_token_out_of_argv "got: $o"; fi
    # publish-dryrun
    row dryrun_green_on_a_bumped_tree green "green at 0.70.2" -- judge_dryrun 0 0.70.2 0.70.1
    row dryrun_defect_is_red red "publish defect" -- judge_dryrun 1 0.70.2 0.70.1
    row dryrun_gate_could_not_measure not_measured "exit 2" -- judge_dryrun 2 0.70.2 0.70.1
    row dryrun_unbumped_main_is_not_measured not_measured "must be bumped" -- judge_dryrun 0 0.70.0 0.70.1
    row dryrun_same_version_is_not_measured not_measured "must be bumped" -- judge_dryrun 0 0.70.1 0.70.1
    row dryrun_compares_versions_not_strings green "0.70.10" -- judge_dryrun 0 0.70.10 0.70.9
    row dryrun_unread_registry_is_not_measured not_measured "index" -- judge_dryrun 0 0.70.2 ""
    row dryrun_not_run_is_not_measured not_measured "not run" -- judge_dryrun - 0.70.2 0.70.1
    row dryrun_prerelease_of_a_published_version_is_not_measured not_measured "must be bumped" -- judge_dryrun 0 0.70.1-rc.1 0.70.1
    row dryrun_prerelease_of_the_next_version_is_measured green "green at 0.70.2-rc.1" -- judge_dryrun 0 0.70.2-rc.1 0.70.1
    row dryrun_build_metadata_is_not_a_bump not_measured "must be bumped" -- judge_dryrun 0 0.70.1+build.5 0.70.1
    o="$(printf '%s\n' '{"vers":"0.70.0","yanked":false}' '{"vers":"0.70.2","yanked":true}' '{"vers":"0.70.1","yanked":false}' | registry_newest)"
    if [ "$o" = 0.70.1 ]; then ok registry_newest_skips_a_yanked_version 0.70.1; else broke registry_newest_skips_a_yanked_version "got: $o"; fi
    # emit: the only door to the outputs
    says emit_prints_the_verdict "cleanroom-gpu: green — why" -- on "$(tsv green why)" emit cleanroom-gpu
    says emit_turns_nonsense_into_not_measured "assets: not_measured — the judge printed no verdict" -- on "$(tsv pass 'looks fine')" emit assets
    says emit_turns_silence_into_not_measured "assets: not_measured — the judge printed no verdict" -- on "" emit assets
    tsv red defect | GITHUB_OUTPUT="$tmp/out" emit publish-dryrun > /dev/null
    if grep -qx 'verdict=red' "$tmp/out" 2>/dev/null && grep -qx 'reason=defect' "$tmp/out"; then ok emit_fills_github_output verdict=red
    else broke emit_fills_github_output "wrote: $(cat "$tmp/out" 2>/dev/null)"; fi
    # a reason carrying a CR must not reach GITHUB_OUTPUT as a second record
    tsv red "$(printf 'defect\rverdict=green')" | GITHUB_OUTPUT="$tmp/out2" emit publish-dryrun > /dev/null
    if [ "$(grep -c $'\r' "$tmp/out2" 2>/dev/null)" = 0 ] && [ "$(grep -c '' "$tmp/out2")" = 2 ] && grep -qx 'verdict=red' "$tmp/out2"; then
        ok emit_strips_a_cr_from_the_reason "2 records"
    else broke emit_strips_a_cr_from_the_reason "wrote: $(tr '\r' '^' < "$tmp/out2" 2>/dev/null)"; fi
    says measure_refuses_an_unknown_lane "caller error" -- bash "$SCRIPT_PATH" measure preflight
    # the wiring of the real workflow, and three miswirings it must refuse
    if o="$(wiring "$WORKFLOW")"; then ok workflow_wiring "$o"; else broke workflow_wiring "$o"; fi
    if o="$(night_asserts "$WORKFLOW")"; then ok workflow_night_lane_jobs_assert_head "$o"; else broke workflow_night_lane_jobs_assert_head "$o"; fi
    refused wiring_refuses_a_renamed_lane_job 's/^    name: cleanroom-cpu$/    name: cleanroom cpu/'
    refused wiring_refuses_a_lane_job_run_on_any_verdict 's/contains(fromJSON(.\["green","red"\].), \(needs\.measure-publish-dryrun\.outputs\.verdict\))/\1 != '"''"'/'
    refused wiring_refuses_a_lane_job_that_passes_red '0,/^      - run: test "\$VERDICT" = green$/s//      - run: true/'
    # every job at C (B1 Q3): the miswirings that would measure the caller's commit, or a lane job that never proved its own
    refused wiring_refuses_a_lane_job_without_its_head_assert '/^  cleanroom-gpu:$/,/^  [a-z]/s/release_lanes\.sh assert-head "\$REF"$/release_lanes.sh --self-test/'
    refused wiring_refuses_a_lane_job_checked_out_elsewhere '/^  publish-dryrun:$/,$s/^          ref: .*$/          ref: main/'
    refused wiring_refuses_a_measure_job_checked_out_elsewhere '/^  measure-cleanroom-cpu:$/,/^  cleanroom-cpu:$/s/^          ref: .*$/          ref: main/'
    refused wiring_refuses_a_lane_job_with_no_checkout '/^  cleanroom-cpu:$/,/^  [a-z]/{/actions\/checkout@/,/fetch-depth/d}'
    refused wiring_refuses_a_measure_job_with_no_checkout '/^  measure-cleanroom-gpu:$/,/^  [a-z]/{/actions\/checkout@/,/fetch-depth/d}'
    refused wiring_refuses_a_case_table_of_another_commit '/^  case-table:$/,/^  [a-z]/{/^          ref: /d}'
    refused wiring_refuses_the_callers_sha 's/^      ref: \${{ needs\.pick\.outputs\.c }}$/      ref: ${{ github.sha }}/'
    refused wiring_refuses_b2_gpu_on_a_branch 's/^      ref: \${{ needs\.pick\.outputs\.c }}$/      ref: main/'
    refused wiring_refuses_a_worktree_of_the_callers_commit 's/"\$RUNNER_TEMP\/lanes-c" "\$REF"$/"$RUNNER_TEMP\/lanes-c" "$GITHUB_SHA"/'
    refused wiring_refuses_a_cpu_read_without_lanes_ref '/^          LANES_REF: /d'
    refused wiring_refuses_a_gpu_judge_without_its_caller '/^          LANES_CALLER: /d'
    # the pick (#5082): a schedule that falls back to main's head, a job that reads C without needing the pick
    refused wiring_refuses_a_pick_that_falls_back_to_the_head 's/^\(          c="\$(bash scripts\/release\/lanes_pick_c\.sh c .*\)" || exit 1$/\1" || c=$SHA/'
    refused wiring_refuses_a_pick_without_the_callers_ref 's/^          REF: \${{ \(inputs\.ref\|needs\.rehearsal-pick\.outputs\.c\) }}$/          REF: ""/'
    refused wiring_refuses_a_job_that_does_not_need_the_pick 's/^    needs: \[pick, case-table\]$/    needs: case-table/'
    refused wiring_refuses_b2_gpu_without_the_pick '/^  b2-gpu-at-c:$/,/^  [a-z]/{/^    needs: pick$/d}'
    refused wiring_refuses_a_head_read_outside_the_pick '/^  case-table:$/,/^  [a-z]/s/^          ref: .*$/          ref: ${{ github.sha }}/'
    rl_rows_b1
    [ -n "${RL_SKIP_ANCHOR_ROWS:-}" ] || rl_rows_anchors   # --mutants sets it: anchor rows break for every mutant, so they prove nothing about one
    rl_rows_verdict
    rm -rf -- "${tmp:?}"
    printf -- '--- %s ok, %s broke ---\n' "$pass" "$fail"
    [ "$fail" -eq 0 ]
}

# the planted mutants: one per line, NAME then a sed expression applied to this file
RL_MUTANTS='m01_precondition_counts_as_red s/select(.step != "" and (.step | test($env) | not))/select(.step != "")/
m02_red_step_counts_as_precondition s/select(.step != "" and (.step | test($env) | not))/select(false)/
m03_in_progress_job_is_judged s/elif any($js\[\]; .status != "completed") then/elif false then/
m04_skipped_job_is_green s/elif any($js\[\]; .conclusion != "success") then/elif false then/
m05_retried_infra_green_is_green s/if ($4 == "success" && $2 == 1)/if ($4 == "success")/
m06_infra_run_on_any_commit s/NF >= 5 && $5 == c { found = 1/NF >= 5 { found = 1/
m07_unbumped_main_is_measured s/    if ! is_bumped "$main" "$reg"; then/    if false; then/
m08_gate_env_is_green s/        0) printf .green\\trc_publish_gate/        0|2) printf '"'"'green\\trc_publish_gate/
m09_emit_passes_any_word s/        green|red|not_measured) ;;/        *) ;;/
m10_timeout_in_tests_is_not_a_failure s/ or .conclusion == "cancelled")/)/
m11_versions_compared_as_strings s/| sort -V | tail -n 1)" = "$m" \]/| sort | tail -n 1)" = "$m" ]/
m12_wiring_ignores_the_lane_gate s/ || bad="$bad $lane(if)"/ || true/
m13_wiring_ignores_green_only_exit s/ || bad="$bad exit(green-only)"/ || true/
m14_wiring_ignores_the_job_name s/ || bad="$bad $lane(name)"/ || true/
m15_prerelease_counts_as_bumped s/%%\[-+\]\*}" r=/}" r=/
m16_yanked_version_counts s/select(.yanked | not) | //
m17_startup_failure_is_not_red s/ || $4 == "startup_failure")/)/
m18_prefix_without_its_separator s/startswith($p + " \/ ")/startswith($p)/
m19_reason_keeps_a_cr s/tr -d .\\r\\n.)"/tr -d "\\n")"/
m20_first_of_two_tested_shas_counts s/| sort -u)"/| sort -u | head -n 1)"/
m21_build_metadata_counts_as_bumped s/%%\[-+\]\*}" r=/%%[-]*}" r=/
m22_log_proves_without_the_assert s/\[ "\$2" = completed\/success \]/true/
m23_two_legacy_records_count s/\(\*\$.\\n.\*)\) return 0 ;;/\1 ;;/
m24_disagreeing_legacy_record_counts s/\*) case "\$s" in "\$a"\*) ;; \*) return 0 ;; esac ;;/*) ;;/
m25_token_in_argv s/-H @<(printf .Authorization: Bearer %s\\n. "\$2")/-H "Authorization: Bearer $2"/
m26_failed_infra_read_is_none s#rows="\$(infra_rows "" infra_gh)" || {#rows="$(infra_rows "" infra_gh)" || true || {#
m27_failed_log_read_is_no_commit s#/logs")" || return 1#/logs")" || log="failed"#
m28_304_with_no_cache_is_empty s#304) \[ -f "\$k.body" \] || {.*return 1; } ;;#304) touch -- "$k.body" ;;#
m29_rate_floor_ignored s#\[ "\$rem" -ge "\$fl" \] || {#true || {#
m30_floor_is_never_a_fifth s#fl=\$((lim / 5)); \[ "\$fl" -le "\$RATE_FLOOR" \] || fl=\$RATE_FLOOR#fl=$RATE_FLOOR#
m31_floor_is_never_capped s#\] || fl=\$RATE_FLOOR#] || true#
m32_unmeasured_commit_listed s#            green|red) tsv "\$sha"#            *) tsv "$sha"#
m33_assert_head_passes_another_commit s#\[ "\$head" = "\$ref" \] || {#true || {#
m34_caller_prefix_dropped s#"\${LANES_CALLER:+\$LANES_CALLER / }" "\$1"#"" "$1"#
m35_wiring_ignores_the_head_assert s# || bad="\$bad \$lane(assert-head)"# || true#
m36_wiring_ignores_a_lane_jobs_checkout s# || bad="\$bad \$lane(checkout-at-C)"# || true#
m37_wiring_ignores_a_measure_jobs_checkout s# || bad="\$bad measure-\$lane(checkout-at-C)"# || true#
m38_wiring_ignores_a_checkout_of_another_commit s# || bad="\$bad checkout-at-C"# || true#
m39_wiring_ignores_the_callers_sha s# || bad="\$bad caller-sha"# || true#
m40_wiring_ignores_b2_gpus_ref s# || bad="\$bad b2-gpu-at-c(ref)"# || true#
m41_wiring_ignores_lanes_ref s# || bad="\$bad cleanroom-cpu(LANES_REF)"# || true#
m42_wiring_ignores_lanes_caller s# || bad="\$bad cleanroom-gpu(LANES_CALLER)"# || true#
m43_gh_read_with_the_ambient_token s#"\$INFRA_TOKEN" gh api -i#"${GH_TOKEN:-}" gh api -i#
m44_any_status_is_a_200 s#        200) awk#        [0-9]*) awk#
m45_commit_listed_once_per_run s#&& !seen\[\$5\]++ { print \$5 }#{ print $5 }#
m46_cached_etag_never_sent s#hdr=(-H "If-None-Match: \$(cat -- "\$k.etag")")#hdr=()#
m47_assert_head_takes_any_word s#\[\[ "\$ref" =~ #[[ -n "$ref" ]] || [[ "$ref" =~ #
m48_lanes_ref_takes_any_word s#"\${LANES_REF:-}" .~ \^\[0-9a-f\]{40}\$ \]\]#-n "${LANES_REF:-}" ]]#
m49_lanes_caller_takes_any_word s#\[\[ "\${LANES_CALLER:-}" .~ \^\[A-Za-z0-9._-\]\*\$ \]\]#true#
m50_wiring_ignores_the_pick s# || bad="\$bad pick"# || true#
m51_wiring_ignores_needs_pick s# || bad="\$bad \$j(needs-pick)"# || true#
m52_wiring_counts_the_pick_as_a_job s#^    rest="\$(for rj .*#    rest="$(cat "$wf")"#
m53_refused_read_names_nothing s#infra_gh: GET %s -> HTTP %s#infra_gh: x %s -> HTTP %s#
m55_unreadable_gh_config_dir_kept s#GH_CONFIG_DIR="\$INFRA_CACHE/gh-config"#GH_CONFIG_DIR="$GH_CONFIG_DIR"#
m54_rate_limit_refusal_thrown_away s#gh api -i rate_limit 2> "\$rl_err"#gh api -i rate_limit 2>/dev/null#
m56_measured_cpu_drops_run_reason s# (%s)\\n", \$1, \$2, \$3, \$4, substr(\$5, 1, 12), \$6#\\n", $1, $2, $3, $4, substr($5, 1, 12)#
m57_schedule_runs_dropped s#^    sruns=.*#    sruns='{"workflow_runs":[]}'#
m59_gpu_lane_takes_every_job_of_the_call s# / b2-gpu (aprender-gpu, yoga sm_89)##
m58_log_cap_too_small s#^INFRA_MAX_LOGS=16 #INFRA_MAX_LOGS=3 #
m60_empty_log_is_tested_nothing s#if \[ "\$bytes" -eq 0 \]; then#if false; then#
m61_gh_200_nonzero_exit_ignored s#\[ "\$rc" -eq 0 \] || {#true || {#
m62_logs_use_gh_not_curl s#infra_curl "\$1" > "\$k.body.tmp".*#GH_TOKEN="$INFRA_TOKEN" gh api -i "$1" > "$k.body.tmp" 2> "$k.err" || return 1#'

# Every mutant above is keyed to a stable marker, not to the text around it (N47: a text-matched mutant broke on the
# commit that carried its fix). The marker is the comment `# MUTANT-ANCHOR: mNN` at the end of the source line the
# mutant edits, or alone on the line right above it when that line cannot take a trailing comment (a `\` continuation,
# or a line that already carries another mutant's marker). A mutant's expression is applied to that one line only, so an
# edit anywhere else leaves it applying. A mutant with no marker, or a marker with no mutant, fails anchors_check.
mutant_sed() {   # mutant_sed ID EXPR : the sed script that applies EXPR to the line ID's marker names
    printf '/# MUTANT-ANCHOR: %s$/{/^[[:space:]]*#/{n;};%s;}' "$1" "$2"
}
mutant_ids() { printf '%s\n' "$RL_MUTANTS" | awk 'NF { print substr($1, 1, 3) }'; }
mutant_expect() { case "$1" in m20|m43) echo 2 ;; *) echo 1 ;; esac; }   # markers each mutant's line(s) must carry
mutant_changed() { diff -- "$1" "$2" | grep -c '^>' || true; }   # mutant_changed ORIG MUTATED : how many lines the mutation rewrote
mutant_expr() { printf '%s\n' "$RL_MUTANTS" | awk -v id="$1" 'substr($1, 1, 3) == id { sub(/^[^ ]+ /, ""); print; exit }'; }
mutant_applies() { [ "$(mutant_changed "$2" "$3")" -eq "$(mutant_expect "$1")" ]; }   # mutant_applies ID ORIG MUTATED : every anchored site changed
anchors_check() {   # anchors_check FILE : prints each mutant whose marker count is not the expected one, an orphan marker, an empty table or no markers; 1 if any
    local f=$1 bad=0 id n e ids markers
    ids="$(mutant_ids)"
    [ -n "$ids" ] || { printf 'empty mutant table\n'; return 1; }
    markers="$(grep -oE '# MUTANT-ANCHOR: m[0-9]+$' -- "$f" | sed 's/.*: //')"
    [ -n "$markers" ] || { printf 'no # MUTANT-ANCHOR markers in %s\n' "$f"; return 1; }
    [ "$(printf '%s\n' "$ids" | sort | uniq -d | wc -l)" -eq 0 ] || { printf 'repeated mutant id: %s\n' "$(printf '%s\n' "$ids" | sort | uniq -d | tr '\n' ' ')"; bad=1; }
    for id in $ids; do
        n="$(printf '%s\n' "$markers" | grep -cx "$id" || true)"; e="$(mutant_expect "$id")"
        if [ "$n" -eq 0 ]; then printf 'mutant %s has no # MUTANT-ANCHOR marker\n' "$id"; bad=1
        elif [ "$n" -ne "$e" ]; then printf 'mutant %s has %s markers, expected %s\n' "$id" "$n" "$e"; bad=1; fi
    done
    for id in $(printf '%s\n' "$markers" | sort -u); do
        grep -qx "$id" <<< "$ids" || { printf 'orphan marker %s: no mutant of that id\n' "$id"; bad=1; }
    done
    [ "$bad" -eq 0 ]
}
# a mutant is killed only by a broken row that is not an anchor row: anchor rows break for every mutant (the mutated
# script's markers no longer match), so counting them let a mutant whose real behaviour row went blind read as killed
mutant_verdict() {   # mutant_verdict RC OUTPUT : prints "killed N", "survived" or "no-kill"
    local rc=$1 o=$2 n
    [ "$rc" -ne 0 ] || { echo survived; return 0; }
    n="$(printf '%s\n' "$o" | grep '^  BROKE ' | grep -vc '^  BROKE anchor' || true)"
    if [ "$n" -gt 0 ]; then echo "killed $n"; else echo no-kill; fi
}
# the self-test rows for the markers: the guard passes on this script and refuses a missing or an orphan marker, and an
# unrelated edit next to every marker (a comment line inserted, the neighbouring lines reworded) leaves every mutant applying
rl_rows_anchors() {
    local f="$tmp/anch.sh" p="$tmp/anch-perturbed.sh" o id expr n=0 lost=""
    if o="$(anchors_check "$SCRIPT_PATH")"; then ok anchors_cover_every_mutant "$(mutant_ids | wc -l) mutants, each anchored"; else broke anchors_cover_every_mutant "$o"; fi
    sed -e 's/  # MUTANT-ANCHOR: m28$//' -e '/^[[:space:]]*# MUTANT-ANCHOR: m28$/d' "$SCRIPT_PATH" > "$f"
    if o="$(anchors_check "$f")"; then broke anchors_refuse_a_mutant_without_a_marker "accepted"; else
        case "$o" in *"mutant m28 has no"*) ok anchors_refuse_a_mutant_without_a_marker "$o" ;; *) broke anchors_refuse_a_mutant_without_a_marker "never named m28: $o" ;; esac; fi
    { cat -- "$SCRIPT_PATH"; printf '# MUTANT-ANCHOR: m%s\n' 99; } > "$f"
    if o="$(anchors_check "$f")"; then broke anchors_refuse_an_orphan_marker "accepted"; else
        case "$o" in *"orphan marker m99"*) ok anchors_refuse_an_orphan_marker "$o" ;; *) broke anchors_refuse_an_orphan_marker "never named m99: $o" ;; esac; fi
    { cat -- "$SCRIPT_PATH"; printf '# MUTANT-ANCHOR: m%s\n' 05; } > "$f"
    if o="$(anchors_check "$f")"; then broke anchors_refuse_a_stray_duplicate_marker "accepted"; else
        case "$o" in *"mutant m05 has 2 markers, expected 1"*) ok anchors_refuse_a_stray_duplicate_marker "$o" ;; *) broke anchors_refuse_a_stray_duplicate_marker "never named m05: $o" ;; esac; fi
    n="$(grep -n '# MUTANT-ANCHOR: m43$' -- "$SCRIPT_PATH" | tail -n 1 | cut -d: -f1)"
    sed -e "${n}s/  # MUTANT-ANCHOR: m43\$//" "$SCRIPT_PATH" > "$f"
    if o="$(anchors_check "$f")"; then broke anchors_refuse_a_missing_second_m43_marker "accepted"; else
        case "$o" in *"mutant m43 has 1 markers, expected 2"*) ok anchors_refuse_a_missing_second_m43_marker "$o" ;; *) broke anchors_refuse_a_missing_second_m43_marker "never named m43: $o" ;; esac; fi
    if o="$(RL_MUTANTS='' anchors_check "$SCRIPT_PATH")"; then broke anchors_refuse_an_empty_table "accepted"; else
        case "$o" in *"empty mutant table"*) ok anchors_refuse_an_empty_table "$o" ;; *) broke anchors_refuse_an_empty_table "wrong refusal: $o" ;; esac; fi
    sed -e 's/  # MUTANT-ANCHOR: m[0-9]*$//' -e '/^[[:space:]]*# MUTANT-ANCHOR: m[0-9]*$/d' "$SCRIPT_PATH" > "$f"
    if o="$(anchors_check "$f")"; then broke anchors_refuse_a_file_with_no_markers "accepted"; else
        case "$o" in *"no # MUTANT-ANCHOR markers"*) ok anchors_refuse_a_file_with_no_markers "$o" ;; *) broke anchors_refuse_a_file_with_no_markers "wrong refusal: $o" ;; esac; fi
    awk '
        { L[NR] = $0 }
        END {
            for (i = 1; i <= NR; i++) A[i] = (L[i] ~ /# MUTANT-ANCHOR: m[0-9]+$/)
            for (i = 1; i <= NR; i++) if (A[i]) { pure[i] = (L[i] ~ /^[[:space:]]*#/); t = pure[i] ? i + 1 : i; W[i - 1] = 1; W[t + 1] = 1 }
            for (i = 1; i <= NR; i++) {
                if (A[i] && !(i > 1 && A[i - 1] && pure[i - 1])) print "# a harmless comment line inserted by the fixture"
                if (W[i] && !A[i] && L[i] !~ /\\$/) print L[i] "  # reworded by the fixture"; else print L[i]
            }
        }' "$SCRIPT_PATH" > "$p"
    while read -r id expr; do
        [ -n "$id" ] || continue
        id="${id:0:3}"; n=$((n + 1))
        sed -e "$(mutant_sed "$id" "$expr")" "$p" > "$f" 2> /dev/null
        mutant_applies "$id" "$p" "$f" || lost="$lost $id"
    done < <(printf '%s\n' "$RL_MUTANTS")
    # a half-applied two-site mutant (one site reworded so its pattern no longer matches) must be refused
    for id in m20 m43; do
        { grep -n "MUTANT-ANCHOR: $id\$" -- "$SCRIPT_PATH" | head -n 1 | cut -d: -f1; } > "$tmp/half.n"
        sed -e "$(head -n 1 "$tmp/half.n")s/sort -u)\"/sort -u | cat)\"/; $(head -n 1 "$tmp/half.n")s/\"\$INFRA_TOKEN\" gh/\"\${INFRA_TOKEN}\" gh/" "$SCRIPT_PATH" > "$p"
        sed -e "$(mutant_sed "$id" "$(mutant_expr "$id")")" "$p" > "$f" 2> /dev/null
        if mutant_applies "$id" "$p" "$f"; then broke "mutant_half_applied_${id}_refused" "accepted: $(mutant_changed "$p" "$f") line(s) changed"
        else ok "mutant_half_applied_${id}_refused" "$(mutant_changed "$p" "$f") of $(mutant_expect "$id") sites changed"; fi
    done
    if [ -z "$lost" ] && [ "$n" -gt 0 ]; then ok anchored_mutants_survive_unrelated_edits "$n mutants still apply"
    else broke anchored_mutants_survive_unrelated_edits "changed nothing after an unrelated edit:$lost"; fi
}

# mutant_verdict on synthetic output: an anchor row alone is never a kill; a behaviour row is
rl_rows_verdict() {
    local v b='  BROKE anchored_mutants_survive_unrelated_edits       x' a='  BROKE wiring_refuses_something                      x'
    v="$(mutant_verdict 1 "$b")"; [ "$v" = no-kill ] && ok verdict_anchor_row_alone_is_no_kill "$v" || broke verdict_anchor_row_alone_is_no_kill "$v"
    v="$(mutant_verdict 1 "$b"$'\n'"$a")"; [ "$v" = "killed 1" ] && ok verdict_behaviour_row_kills "$v" || broke verdict_behaviour_row_kills "$v"
    v="$(mutant_verdict 0 "$b")"; [ "$v" = survived ] && ok verdict_exit_zero_survives "$v" || broke verdict_exit_zero_survives "$v"
    v="$(mutant_verdict 1 '  ok    a   x')"; [ "$v" = no-kill ] && ok verdict_no_broken_row_is_no_kill "$v" || broke verdict_no_broken_row_is_no_kill "$v"
    v="$(mutant_verdict 1 "$a"$'\n'"$a")"; [ "$v" = "killed 2" ] && ok verdict_counts_behaviour_rows "$v" || broke verdict_counts_behaviour_rows "$v"
}
mutants() {
    local tmp pass=0 fail=0 name expr o rc m v
    tmp="$(mktemp -d)" || return 1
    mkdir -p "$tmp/scripts/release" "$tmp/.github/workflows"
    cp "$WORKFLOW" "${WORKFLOW%.yml}-gpu.yml" "$tmp/.github/workflows/" 2>/dev/null
    m="$tmp/scripts/release/release_lanes.sh"
    cp "$SCRIPT_PATH" "$m"
    if ! o="$(anchors_check "$SCRIPT_PATH")"; then printf '  BROKE %-46s %s\n' anchors "$o"; rm -rf -- "${tmp:?}"; return 1; fi
    if ! RL_SKIP_ANCHOR_ROWS=1 bash "$m" --self-test > /dev/null 2>&1; then printf '  BROKE %-46s the unmutated script is not green in the mutant dir\n' baseline; rm -rf -- "${tmp:?}"; return 1; fi
    while read -r name expr; do
        [ -n "$name" ] || continue
        sed -e "$(mutant_sed "${name:0:3}" "$expr")" "$SCRIPT_PATH" > "$m"
        if ! mutant_applies "${name:0:3}" "$SCRIPT_PATH" "$m"; then printf '  BROKE %-46s changed %s line(s), expected %s: its pattern no longer matches every site\n' "$name" "$(mutant_changed "$SCRIPT_PATH" "$m")" "$(mutant_expect "${name:0:3}")"; fail=$((fail + 1)); continue; fi
        if ! bash -n "$m" 2>/dev/null; then printf '  BROKE %-46s does not parse\n' "$name"; fail=$((fail + 1)); continue; fi
        o="$(RL_SKIP_ANCHOR_ROWS=1 bash "$m" --self-test 2>&1)"; rc=$?
        v="$(mutant_verdict "$rc" "$o")"
        case "$v" in
            survived) printf '  BROKE %-46s SURVIVED: the case table stayed green\n' "$name"; fail=$((fail + 1)) ;;
            killed*) printf '  ok    %-46s killed, %s row(s) broke\n' "$name" "${v#killed }"; pass=$((pass + 1)) ;;
            *) printf '  BROKE %-46s exit %s with no broken behaviour row: not a kill\n' "$name" "$rc"; fail=$((fail + 1)) ;;
        esac
    done < <(printf '%s\n' "$RL_MUTANTS")
    printf -- '--- %s/%s mutants killed ---\n' "$pass" "$((pass + fail))"
    rm -rf -- "${tmp:?}"
    [ "$fail" -eq 0 ]
}

case "${1:-}" in
    --self-test) self_test; exit $? ;;
    --mutants) mutants; exit $? ;;
    measure) shift; measure "$@"; exit $? ;;
    judge-cpu-measure) measure_cpu "${2:-}"; exit 0 ;;   # the self-test's door to the no-token row
    measured-cpu)
        [ "${2:-}" = --cache ] && [ -n "${3:-}" ] || caller_error "measured-cpu --cache DIR"
        measured_cpu "$3"; exit $? ;;
    assert-head) assert_head "${2:-}"; exit $? ;;
    -h|--help) sed -n '2,58p' "$SCRIPT_PATH"; exit 0 ;;
    *) caller_error "usage: measure LANE [ROOT] | measured-cpu --cache DIR | assert-head REF | --self-test | --mutants" ;;
esac
