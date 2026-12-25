#!/usr/bin/env bash
# full_run_clock.sh — the full test run of main by the clock.
# A FULL RUN is a run of ci.yml on main with event schedule or workflow_dispatch. A push run is not one.
# clock   Starts ci.yml on main unless a full run started 12 h ago or less is waiting or going, or the newest commit has a verdict.
# USAGE   clock [--dry-run] | --self-test (planted runs, no network); --repo O/R
# EXIT    0 done or nothing to do · 1 a read or a write failed · 2 caller error
set -euo pipefail

GH="${GH:-gh}"
SCRATCH=(); trap 'rm -rf -- "${SCRATCH[@]}"' EXIT

die() { echo "full_run_clock: $*" >&2; exit 1; }
read_runs() { # read_runs <out> [query]: the full runs of ci.yml on main, newest first
    local ev one
    : >"$1.raw"
    for ev in schedule workflow_dispatch; do
        one=$("$GH" api "repos/$REPO/actions/workflows/ci.yml/runs?branch=main&event=$ev&per_page=100${2:-}") || return 1
        printf '%s\n' "$one" >>"$1.raw"
    done
    jq -s '[.[] | .workflow_runs[] | {id, sha: .head_sha, event, status, conclusion, created: .created_at, started: (.run_started_at // .created_at), url: .html_url}] | sort_by(.created) | reverse' "$1.raw" >"$1"
}

clock() { # clock <dry: true|false>
    local head open going had
    head=$("$GH" api "repos/$REPO/commits/main" --jq .sha) || die "cannot read the newest commit of main; nothing started"
    [[ $head =~ ^[0-9a-f]{40}$ ]] || die "the newest commit of main reads '$head'; nothing started"
    read_runs "$T/runs" || die "cannot read the full runs; nothing started"
    # a run GitHub never ends must not stop the clock: past 12 h since its last start it is not there; no age, no start.
    open=$(jq -r --argjson now "${CLOCK_NOW:-null}" '.[] | select(.status != "completed") | (($now // now) - (.started | fromdateiso8601)) as $a
        | "\(if $a > 43200 then "ghost" else "young" end) run \(.id) \(.status), started \(.started), \($a / 3600 | floor) h old"' "$T/runs") \
        || die "cannot read the age of a full run; nothing started"
    sed -n 's/^ghost /not counted, older than 12 h: /p' <<<"$open"
    going=$(sed -n '/^young /{s///p;q}' <<<"$open")
    [ -z "$going" ] || { echo "no start: a full run is waiting or going ($going)"; return 0; }
    had=$(jq -r --arg h "$head" '[.[] | select(.sha == $h and (.conclusion | IN("success", "failure", "timed_out")))][0]
        // empty | "run \(.id) \(.conclusion)"' "$T/runs")
    [ -z "$had" ] || { echo "no start: the newest commit ${head:0:9} has a finished full run ($had)"; return 0; }
    [ "$1" != true ] || { echo "dry run: would start ci.yml on main (newest commit ${head:0:9})"; return 0; }
    # clock=true: ci.yml measures no coverage in this run; a hand start leaves the input off and does.
    "$GH" workflow run ci.yml --repo "$REPO" --ref main -f clock=true || die "the start of ci.yml on main failed"
    echo "started ci.yml on main: the newest commit ${head:0:9} had no full run with a verdict"
}

# ── the case table ──────────────────────────────────────────────────────────
self_test() {
    local d st fails=0 rows=0
    d="$(mktemp -d)"; SCRATCH+=("$d")
    cat >"$d/gh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$D/calls"
if [ -n "${FAIL:-}" ]; then case "$*" in *"$FAIL"*) exit 1 ;; esac; fi
case "$*" in
    "api repos/o/r/commits/main"*) cat "$D/head" ;;
    *"event=schedule&"*) cat "$D/schedule" ;;
    *"event=workflow_dispatch&"*) cat "$D/dispatch" ;;
esac
exit 0
EOF
    chmod +x "$d/gh"
    local A=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa B=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb C=cccccccccccccccccccccccccccccccccccccccc

    r() { # r <id> <sha> <status> <conclusion|null> <day made> [day started again]
        local c="\"$4\""; [ "$4" != null ] || c=null
        printf '{"id":%s,"head_sha":"%s","event":"schedule","status":"%s","conclusion":%s,"created_at":"2026-01-%sT00:00:00Z",%s"html_url":"https://x/runs/%s"}' \
            "$1" "$2" "$3" "$c" "$5" "${6:+\"run_started_at\":\"2026-01-$6T00:00:00Z\",}" "$1"
    }
    list() { local IFS=,; printf '{"workflow_runs":[%s]}' "$*"; }
    world() { printf '%s\n' "$C" >"$d/head"; list "$@" >"$d/schedule"; list >"$d/dispatch"; } # schedule runs; head is C
    check() { # check <name> <want rc> <fail substr> "<args>" <+must|-must-not on output and gh calls>...
        local name="$1" want="$2" fail="$3" args="$4" got=0 out all p ok=1
        shift 4; rows=$((rows + 1)); : >"$d/calls"
        # shellcheck disable=SC2086
        out=$(env D="$d" FAIL="$fail" CLOCK_NOW="${CLOCK_NOW:-1767333600}" GH="$d/gh" bash "${BASH_SOURCE[0]}" $args --repo o/r 2>&1) || got=$?
        all="$(cat "$d/calls")"$'\n'"$out"
        [ "$got" = "$want" ] || ok=0
        for p in "$@"; do
            case "$p" in
                +*) grep -qF -- "${p#+}" <<<"$all" || ok=0 ;;
                -*) ! grep -qF -- "${p#-}" <<<"$all" || ok=0 ;;
            esac
        done
        if [ "$ok" = 1 ]; then echo "ok    $name"; else echo "FAIL  $name (rc $got, want $want)"; sed 's/^/      /' <<<"$all"; fails=$((fails + 1)); fi
    }
    local S="+workflow run ci.yml --repo o/r --ref main -f clock=true" N="-workflow run"

    world "$(r 1 $C completed success 01)"
    check clock_green_on_head_does_nothing 0 "" clock "$N" "+has a finished full run" "+branch=main&event=schedule" "+branch=main&event=workflow_dispatch"
    world "$(r 1 $C completed failure 01)"
    check clock_red_on_head_is_a_verdict 0 "" clock "$N" "+run 1 failure"
    world "$(r 1 $C completed cancelled 01)"
    check clock_cancelled_on_head_is_no_verdict 0 "" clock "$S"
    world "$(r 1 $B completed success 01)"
    check clock_new_commit_starts_one 0 "" clock "$S"
    world
    check clock_no_run_at_all_starts_one 0 "" clock "$S"
    for st in queued in_progress waiting pending requested; do
        world "$(r 2 $B $st null 02)" "$(r 1 $A completed success 01)"
        check "clock_${st}_run_blocks" 0 "" clock "$N" "+is waiting or going (run 2 $st"
    done
    world; list "$(r 3 $B queued null 02)" >"$d/dispatch"
    check clock_hand_run_waiting_blocks 0 "" clock "$N" "+run 3 queued"
    world "$(r 2 $B queued null 02)"  # made 2026-01-02T00:00Z; a run older than 12 h is one GitHub never ends
    CLOCK_NOW=1767355140 check clock_run_of_11h59_counts 0 "" clock "$N" "+is waiting or going (run 2 queued"
    CLOCK_NOW=1767355200 check clock_run_of_exactly_12h_counts 0 "" clock "$N" "+is waiting or going (run 2 queued"
    CLOCK_NOW=1767355260 check clock_run_of_12h01_is_not_there 0 "" clock "$S" "+not counted, older than 12 h: run 2 queued" "+12 h old"
    CLOCK_NOW=null check clock_the_real_time_is_read 0 "" clock "$S" "+older than 12 h: run 2"  # a run of 2026-01-02
    world "$(r 3 $B in_progress null 02)" "$(r 1 $A queued null 01)"
    check clock_young_beside_a_ghost_counts 0 "" clock "$N" "+(run 3 in_progress" "+older than 12 h: run 1"
    world "$(r 2 $B queued null 01 02)"  # made a day ago, started again 6 h ago
    check clock_run_started_again_counts 0 "" clock "$N" "+is waiting or going (run 2 queued" "+6 h old"
    world "$(r 2 $B queued null 02)"; sed -i 's/2026-01-02T00:00:00Z/x/' "$d/schedule"
    check clock_unreadable_age_is_red 1 "" clock "$N" "+cannot read the age"
    world
    check clock_dry_run_starts_nothing 0 "" "clock --dry-run" "$N" "+would start"
    DRY_RUN=true check clock_dry_run_by_environment_starts_nothing 0 "" clock "$N" "+would start"
    check clock_failed_run_read_starts_nothing 1 "event=workflow_dispatch" clock "$N"
    check clock_failed_head_read_starts_nothing 1 "commits/main" clock "$N"
    check clock_failed_start_is_red 1 "workflow run" clock "+start of ci.yml on main failed"

    echo "full_run_clock self-test: $((rows - fails)) ok, $fails failed"
    [ "$fails" = 0 ]
}

main() {
    local cmd="${1:-}" dry="${DRY_RUN:-false}" REPO="${GITHUB_REPOSITORY:-}" T
    [ $# -eq 0 ] || shift
    while [ $# -gt 0 ]; do
        case "$1" in
            --repo) REPO="${2:-}"; shift 2 ;;
            --dry-run) dry=true; shift ;;
            *) echo "full_run_clock: unknown argument $1" >&2; return 2 ;;
        esac
    done
    case "$cmd" in
        --self-test) self_test ;;
        clock)
            [ -n "$REPO" ] || { echo "full_run_clock: --repo O/R is required" >&2; return 2; }
            T="$(mktemp -d)"; SCRATCH+=("$T")
            clock "$dry" ;;
        *) echo "usage: full_run_clock.sh clock [--dry-run] | --self-test  (--repo O/R)" >&2; return 2 ;;
    esac
}

main "$@"
