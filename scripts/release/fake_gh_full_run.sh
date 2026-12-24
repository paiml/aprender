#!/usr/bin/env bash
# fake_gh_full_run.sh -- TEST ONLY. Stands in for `gh` (GH=...) in `sha_checks.sh --self-test` and in the release
# falsifiers. It answers ONLY the full-run query of sha_checks.sh, with JSON built from FAKE_FULL_RUN, and runs
# the caller's own --jq filter over it, so the real filter is what gets tested. Nothing is ever green by default:
# an unset or empty FAKE_FULL_RUN, or any other call, is a failed read.
#
# FAKE_FULL_RUN: ';'-separated items. A run is "<event> [k=v ...]" (ids 1000, 1001, ... in order, later = newer):
#   id= attempt= status= concl= made=HH ended=HH path= branch= (main; '-' = none), <job>=<conclusion|RUNNING|-> for x86-main,
#   determinism, shard1..shard4, workspace-test, gate (all SUCCESS unless said; '-' = no such job; "gate+" = a
#   second job of that name; any other key is a job name as it stands).
# Whole-answer items: @sha=<commit that has the runs; any other has none> @oid=<commit answered for> @pins=N
#   @truncated (ci/sections.yml cut) @more (pages left) @cut (a job not returned) @page2 (runs 2.. on page two) @none
# FAKE_GH_LOG (optional): each call's commit is appended to it. FAKE_WANT_TOKEN: a read with another GH_TOKEN fails.
set -uo pipefail
[ -n "${FAKE_FULL_RUN:-}" ] || { echo "fake gh: no FAKE_FULL_RUN, so this read fails" >&2; exit 1; }
[ "${1:-} ${2:-}" = "api graphql" ] || { echo "fake gh: not the full-run query: $*" >&2; exit 1; }
[ -z "${FAKE_WANT_TOKEN:-}" ] || [ "${GH_TOKEN:-}" = "$FAKE_WANT_TOKEN" ] || { echo "fake gh: this token does not read it" >&2; exit 1; }
shift 2
filter="" sha="" query="" paginate=0
while [ $# -gt 0 ]; do
    case "$1" in
        --jq) filter=$2; shift ;;
        --paginate) paginate=1 ;;
        -f) case "$2" in query=*) query=${2#query=} ;; s=*) sha=${2#s=} ;; esac; shift ;;
    esac
    shift
done
[[ $query == *'branch{name}'*'filterBy:{checkType:LATEST}'* ]] || { echo "fake gh: not the full-run query" >&2; exit 1; }
[ -z "${FAKE_GH_LOG:-}" ] || printf 'full-run %s\n' "$sha" >> "$FAKE_GH_LOG"

oid=$sha only="" pins=4 truncated=false more=false cut=0 page2=0
runs=()
IFS=';' read -r -a items <<< "$FAKE_FULL_RUN"
for item in "${items[@]}"; do
    case "$item" in
        @sha=*) only=${item#@sha=} ;;
        @oid=*) oid=${item#@oid=} ;;
        @pins=*) pins=${item#@pins=} ;;
        @truncated) truncated=true ;;
        @more) more=true ;;
        @cut) cut=1 ;;
        @page2) page2=1 ;;
        @none | "") ;;
        *) runs+=("$item") ;;
    esac
done
if [ -n "$only" ] && [ "$only" != "$sha" ]; then runs=(); fi

# suite INDEX "EVENT k=v ..." -> one checkSuite node
suite() {
    local ev rest kv k v name jobs=""
    local id=$((1000 + $1)) attempt=1 status=COMPLETED concl=SUCCESS made="0$1" ended="" path=.github/workflows/ci.yml branch=main
    local -A job=([x86-main]=SUCCESS [determinism]=SUCCESS [shard1]=SUCCESS [shard2]=SUCCESS [shard3]=SUCCESS
        [shard4]=SUCCESS [workspace-test]=SUCCESS [gate]=SUCCESS)
    read -r ev rest <<< "$2"
    for kv in $rest; do
        k=${kv%%=*} v=${kv#*=}
        case "$k" in
            id) id=$v ;; attempt) attempt=$v ;; status) status=$v ;; concl) concl=$v ;;
            made) made=$v ;; ended) ended=$v ;; path) path=$v ;; branch) branch=$v ;;
            *) job["$k"]=$v ;;
        esac
    done
    for k in "${!job[@]}"; do
        v=${job[$k]} name=${k%+}
        [ "$v" != - ] || continue
        case "$name" in shard[0-9]) name="workspace-test-shard (${name#shard}, $pins)" ;; esac
        if [ "$v" = RUNNING ]; then jobs+="$name"$'\t'IN_PROGRESS$'\t'-$'\n'; else jobs+="$name"$'\t'COMPLETED$'\t'"$v"$'\n'; fi
    done
    printf '%s' "$jobs" | jq -R -s -c --argjson id "$id" --argjson attempt "$attempt" --argjson cut "$cut" --arg ev "$ev" \
        --arg status "$status" --arg concl "$concl" --arg made "$made" --arg ended "${ended:-$made}" --arg path "$path" --arg branch "$branch" '
        def n: if . == "-" then null else . end;
        (split("\n") | map(select(length > 0) | split("\t") | {name: .[0], status: .[1], conclusion: (.[2] | n)})) as $j
        | {status: $status, conclusion: ($concl | n), branch: (if $branch == "-" then null else {name: $branch} end),
           workflowRun: {databaseId: $id, runAttempt: $attempt, event: $ev, createdAt: "2026-01-01T\($made):00:00Z",
                         updatedAt: "2026-01-01T\($ended):00:00Z", file: {path: $path}},
           checkRuns: {totalCount: (($j | length) + $cut), nodes: $j}}'
}

nodes=()
for i in "${!runs[@]}"; do nodes+=("$(suite "$i" "${runs[$i]}")"); done

# ci/sections.yml as far as the reader looks: the pins, another pinned job, and a decoy after the block
text=$'matrix-pins:\n  workspace-test-shard:\n'
for ((i = 1; i <= pins; i++)); do text+="    - {shard: $i, shards: $pins}"$'\n'; done
text+=$'  guard-cargo-shard:\n    - {shard: 1, shards: 1}\njobs:\n  workspace-test-shard:\n    - {shard: 9, shards: 9}\n'

# page NEXT [node...] -> run the caller's filter over one page of the answer
page() {
    local next=$1
    shift
    printf '%s\n' "$@" | jq -s -c --arg oid "$oid" --arg text "$text" --argjson truncated "$truncated" --argjson next "$next" '
        {data: {repository: {object: {oid: $oid, file: {object: {text: $text, isTruncated: $truncated}},
         checkSuites: {pageInfo: {hasNextPage: $next, endCursor: "c"}, nodes: .}}}}}' | jq -r "$filter"
}
if [ "$page2" = 1 ] && [ "${#nodes[@]}" -gt 1 ]; then
    page true "${nodes[0]}" || exit 1
    [ "$paginate" = 0 ] || page "$more" "${nodes[@]:1}" || exit 1
else
    page "$more" "${nodes[@]+"${nodes[@]}"}" || exit 1
fi
