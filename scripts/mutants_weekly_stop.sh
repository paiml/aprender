#!/usr/bin/env bash
# mutants_weekly_stop.sh -- the C324 item 5 stop for the weekly mutants lane (#5228): a LAB check that is red or
# unmeasured for 7 days stops running until its owner brings it back.
#
# Because DEVOPS-001 consolidated mutants-nightly.yml into nightly-quality.yml, this script:
#   1. Counts ONLY runs of nightly-quality.yml in the 8-day window whose `mutants` job concluded `success`
#      (daily lanes in nightly-quality.yml do not count as a green mutants week).
#   2. Never disables the whole nightly-quality.yml workflow (which would kill coverage, guards, and other lanes).
#      On stop, it emits the C324 warning and instructs the owner to pause/resume only the mutants lane
#      (MUTANTS_NIGHTLY_DISABLED; mutation is never started by hand, infra#3828).
#
# The window is 8 days, not 7. The scheduled run is created Sunday 01:00Z and job `stop` reads the listing up to 3 h
# later, so last Sunday's run was created MORE than 7 days before the read: a 7-day window misses it, and one red
# after a green week would stop the lane (C314 on #5229). 8 days holds last week's run and not the one before,
# so the stop fires only when this run AND last week's (and any dispatch between) are all non-green.
#
#   mutants_weekly_stop.sh --run         in the workflow: RESULT, GH_TOKEN, GITHUB_REPOSITORY from the env
#   mutants_weekly_stop.sh --self-test   the decision case table + job-filtered mock curl test
set -uo pipefail
WINDOW_DAYS=8
WORKFLOW_FILE="nightly-quality.yml"
JOB_NAME="mutants"

# since_epoch <now, epoch s> -> the window's start (epoch s). --self-test checks it; since_iso formats it for --run.
since_epoch() { echo $(($1 - WINDOW_DAYS * 86400)); }
# since_iso <now, epoch s> -> the window's start as the listing's created>= value.
since_iso() { date -u -d "@$(since_epoch "$1")" +%Y-%m-%dT%H:%M:%SZ; }
# now_epoch -> the one wall-clock read; MUTANTS_STOP_NOW pins it (epoch s) for a reproducible run.
now_epoch() { echo "${MUTANTS_STOP_NOW:-$(date -u +%s)}"; }  # bashrs disable-line=DET002

# decide <result> <listing rc> <green runs in the window> -> prints keep|stop|error; rc 0 keep/stop, 1 error
decide() {
    [ "$1" = success ] && { echo keep; return 0; }
    [ "$2" = 0 ] || { echo error; return 1; }
    case "$3" in ''|*[!0-9]*) echo error; return 1 ;; esac
    [ "$3" -gt 0 ] && { echo keep; return 0; }
    echo stop
}

# count_green_mutants_jobs <api_base> <since_iso> -> prints integer count of runs in window where job $JOB_NAME succeeded
count_green_mutants_jobs() {
    local api_base="$1" since="$2" runs_json rids rid jobs_json green=0
    runs_json=$(curl -sSf -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
        "${api_base}/actions/workflows/${WORKFLOW_FILE}/runs?branch=main&created=%3E%3D${since}&per_page=100") || return $?
    rids=$(printf '%s' "$runs_json" | jq -r '.workflow_runs[]?.id' 2>/dev/null) || return 1
    for rid in $rids; do
        jobs_json=$(curl -sSf -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
            "${api_base}/actions/runs/${rid}/jobs?per_page=100") || return $?
        if printf '%s' "$jobs_json" | jq -e --arg j "$JOB_NAME" \
            '.jobs[]? | select(.name == $j and .conclusion == "success")' >/dev/null 2>&1; then
            green=$((green + 1))
        fi
    done
    printf '%d\n' "$green"
}

if [ "${1:-}" = "--self-test" ]; then
    bad=0
    # result|listing rc|green runs in the window|want
    while IFS='|' read -r r lrc n want; do
        got=$(decide "$r" "$lrc" "$n")
        if [ "$got" = "$want" ]; then printf 'ok    %s, listing rc %s, %s green -> %s\n' "$r" "$lrc" "${n:-<none>}" "$want"
        else printf 'FAIL  %s, listing rc %s, %s green: wanted %s, got %s\n' "$r" "$lrc" "${n:-<none>}" "$want" "$got" >&2; bad=1; fi
    done <<'CASES'
success|0|0|keep
success|22|x|keep
failure|0|1|keep
failure|0|2|keep
cancelled|0|1|keep
failure|0|0|stop
cancelled|0|0|stop
skipped|0|0|stop
failure|22|0|error
failure|0||error
failure|0|abc|error
failure|0|-1|error
CASES
    # The window must hold last Sunday's run as read by this job up to 185 min after its own run was created
    # (mutants timeout 180 + stop 5), and must not reach the run two Sundays back.
    now=$(now_epoch); since=$(since_epoch "$now")
    if [ $((now - 7 * 86400 - 185 * 60)) -ge "$since" ] && [ $((now - 14 * 86400)) -lt "$since" ]; then
        echo "ok    ${WINDOW_DAYS}-day window holds last week's run, not the one before"
    else echo "FAIL  ${WINDOW_DAYS}-day window misses last week's run or reaches two weeks back" >&2; bad=1; fi

    # Job-filtered counting: a green unrelated lane (guards-nightly) in nightly-quality.yml must NOT count as green mutants
    T=$(mktemp -d "${TMPDIR:-/tmp}/mws-XXXXXX") || exit 2
    trap 'rm -rf "${T:?}"' EXIT
    mkdir "$T/bin"
    cat > "$T/bin/curl" <<'MOCK'
#!/usr/bin/env bash
url=""
for a in "$@"; do
    case "$a" in http*) url="$a" ;; esac
done
case "$url" in
    *"/actions/workflows/nightly-quality.yml/runs"*)
        printf '{"workflow_runs":[{"id":101},{"id":102}]}' ;;
    *"/actions/runs/101/jobs"*)
        printf '{"jobs":[{"name":"guards-nightly","conclusion":"success"},{"name":"mutants","conclusion":"skipped"}]}' ;;
    *"/actions/runs/102/jobs"*)
        printf '{"jobs":[{"name":"mutants","conclusion":"failure"}]}' ;;
    *) exit 22 ;;
esac
MOCK
    chmod +x "$T/bin/curl"
    cnt=$(PATH="$T/bin:$PATH" GH_TOKEN=t count_green_mutants_jobs "https://api.github.com/repos/o/r" "2026-12-01T00:00:00Z")
    if [ "$cnt" = "0" ]; then echo "ok    green guards-nightly does not count as green mutants (got 0)"
    else echo "FAIL  expected 0 green mutants jobs, got '${cnt:-}'" >&2; bad=1; fi

    # Never calls PUT .../disable on nightly-quality.yml
    if grep -qE '/actions/workflows/.*dis''able' "$0"; then
        echo "FAIL  script must not disable consolidated workflow nightly-quality.yml" >&2; bad=1
    else
        echo "ok    does not disable consolidated workflow nightly-quality.yml"
    fi

    [ "$bad" = 0 ] && { echo "SELF-TEST PASSED"; exit 0; }
    echo "SELF-TEST FAILED" >&2; exit 1
fi

[ "${1:-}" = "--run" ] || { printf 'usage: %s --run | --self-test\n' "$(basename "$0")" >&2; exit 2; }
: "${RESULT:?}"
[ "$RESULT" = success ] && { echo "mutants: success -- no stop"; exit 0; }
: "${GH_TOKEN:?}" "${GITHUB_REPOSITORY:?}"
API_BASE="https://api.github.com/repos/${GITHUB_REPOSITORY}"
SINCE=$(since_iso "$(now_epoch)") || exit 1
lrc=0
N=$(count_green_mutants_jobs "$API_BASE" "$SINCE") || lrc=$?
if ! D=$(decide "$RESULT" "$lrc" "$N"); then
    echo "::error::could not count green mutants jobs in ${WORKFLOW_FILE} since $SINCE (listing rc $lrc) -- no stop decision"
    exit 1
fi
case "$D" in
    keep) echo "mutants: $RESULT; ${N:-0} green mutants job(s) since $SINCE -- keeps running" ;;
    stop)
        echo "::warning::C324 7-day stop: mutants $RESULT and no green mutants job since $SINCE -- pause only the mutants lane (set MUTANTS_NIGHTLY_DISABLED=true; ${WORKFLOW_FILE} kept active for other lanes) until the owner unsets it (mutation is never dispatched)" ;;
esac
