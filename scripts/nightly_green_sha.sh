#!/usr/bin/env bash
# nightly_green_sha.sh — the commit the nightly builds: HEAD when its checks are green, else the newest green
# first-parent main commit within a bounded window (aprender #7462, child 2 of #7017).
#
# Usage:
#   nightly_green_sha.sh <head-sha> [--repo O/R] [--window N]   prints one verdict on stdout:
#                                                                  <sha>        the commit to build
#                                                                  ci-pending   HEAD is still running or undecided: retry later
#                                                                  red-ci       no green commit in the window
#                                                                  (exit 3, no stdout) a state read failed: no verdict
#   nightly_green_sha.sh --self-test                            nine falsifier cases, offline
#
# Rules (design receipt handoff/release-cop/quorum-7017-c2-1659, GO):
#   - HEAD pending or unknown -> ci-pending (nightly_gate_retry.sh retries; no fallback to an older commit).
#   - Walk main's first-parent history, newest first, at most WINDOW commits (default 20).
#   - The decider is the check named "ci / gate" (#7462); other checks do not decide.
#   - A green commit is selected. A failed commit is skipped. A pending or unknown older commit is skipped too:
#     an older commit is shipped only when it is verified green.
#   - No green commit in the window -> red-ci.
# State: GitHub GraphQL statusCheckRollup contexts, one read per commit. The self-test reads a stubbed gh instead.
set -euo pipefail

WINDOW=20

usage() { echo "usage: nightly_green_sha.sh <head-sha> [--repo O/R] [--window N] | --self-test" >&2; exit 2; }

# pick <state-fn> <sha>... (newest first, already windowed). Prints the verdict.
# HEAD that is not yet decided (pending or unknown) waits: no fallback to an older commit.
# A state read that fails returns 3 with no verdict on stdout.
pick() {
  local state_fn="$1"; shift
  local i=0 sha st
  for sha in "$@"; do
    st="$("$state_fn" "$sha")" || { echo "::error::state read failed for $sha" >&2; return 3; }
    if [ "$i" -eq 0 ] && { [ "$st" = pending ] || [ "$st" = unknown ]; }; then echo ci-pending; return 0; fi
    if [ "$st" = success ]; then echo "$sha"; return 0; fi
    i=$((i + 1))
  done
  echo red-ci
}

# GraphQL statusCheckRollup reply on stdin -> the state of the check named "ci / gate" (#7462):
# success | failure | pending | unknown. Other checks do not decide; a missing gate is unknown.
gate_state_from_json() {
  jq -r '
    [ (.data.repository.object.statusCheckRollup.contexts.nodes // [])[]
      | if .__typename == "CheckRun"
        then {n: .name, s: (if .status == "COMPLETED" then .conclusion else "PENDING" end)}
        else {n: .context, s: .state} end ]
    | map(select(.n == "ci / gate")) | first as $g
    | if $g == null then "unknown"
      elif $g.s == "SUCCESS" then "success"
      elif ($g.s | IN("FAILURE","ERROR","TIMED_OUT","CANCELLED","ACTION_REQUIRED","STARTUP_FAILURE","STALE")) then "failure"
      elif ($g.s | IN("PENDING","EXPECTED","QUEUED","IN_PROGRESS","WAITING","REQUESTED")) then "pending"
      else "unknown" end'
}

# real state: one GraphQL read per commit; a failed read returns non-zero (no verdict)
live_state() {
  local sha="$1" raw
  raw="$(gh api graphql -F owner="${REPO%%/*}" -F name="${REPO#*/}" -F oid="$sha" -f query='
    query($owner:String!,$name:String!,$oid:GitObjectID!){
      repository(owner:$owner,name:$name){ object(oid:$oid){ ... on Commit {
        statusCheckRollup { contexts(first:100) { nodes {
          __typename
          ... on CheckRun { name status conclusion }
          ... on StatusContext { context state }
        } } } } } } }')" || return 1
  printf '%s' "$raw" | gate_state_from_json
}

# fixture state: the self-test writes "<sha> <state>" lines; a missing sha is unknown
fixture_state() {
  local s
  s="$(awk -v k="$1" '$1==k {print $2; exit}' "$NIGHTLY_FIXTURE")"
  echo "${s:-unknown}"
}

self_test() {
  local dir cases=0 fails=0 got
  dir="$(mktemp -d)"
  trap 'rm -rf -- "${dir:?}"' RETURN
  NIGHTLY_FIXTURE="$dir/fix"; export NIGHTLY_FIXTURE

  # run <name> <want> <fixture lines, newest first>; the window is applied as in the real path
  run() {
    local name="$1" want="$2" line
    shift 2
    : > "$NIGHTLY_FIXTURE"
    local commits=()
    for line in "$@"; do printf '%s\n' "$line" >> "$NIGHTLY_FIXTURE"; commits+=("${line%% *}"); done
    commits=("${commits[@]:0:$WINDOW}")
    got="$(pick fixture_state "${commits[@]}")"
    cases=$((cases + 1))
    if [ "$got" = "$want" ]; then echo "PASS $name -> $got"; else echo "FAIL $name: want $want got $got"; fails=$((fails + 1)); fi
  }

  run "1 HEAD green builds HEAD"               "h1"      "h1 success" "p2 success"
  run "2 HEAD pending is ci-pending"           "ci-pending" "h1 pending" "p2 success"
  run "3 red HEAD falls back to newest green"  "p2"      "h1 failure" "p2 success" "p3 success"
  run "4 all red in window is red-ci"          "red-ci"  "h1 failure" "p2 failure" "p3 failure"
  local old=() i
  for i in $(seq 1 20); do old+=("c$i failure"); done
  run "5 green only past the window is red-ci" "red-ci"  "${old[@]}" "old success"

  # live path: gh is stubbed. <sha>.json holds that commit's statusCheckRollup reply; GH_FAIL_SHA makes its read fail.
  NIGHTLY_JSON_DIR="$dir"; export NIGHTLY_JSON_DIR
  REPO="paiml/aprender"; export REPO
  gh() {
    local a sha=""
    for a in "$@"; do case "$a" in oid=*) sha="${a#oid=}" ;; esac; done
    if [ -n "${GH_FAIL_SHA:-}" ] && [ "$sha" = "$GH_FAIL_SHA" ]; then return 1; fi
    cat "$NIGHTLY_JSON_DIR/$sha.json" 2>/dev/null
  }
  # put <sha> <check-node>...: one statusCheckRollup reply with those check nodes
  put() {
    local sha="$1"; shift
    printf '{"data":{"repository":{"object":{"statusCheckRollup":{"contexts":{"nodes":[%s]}}}}}}' "$(IFS=,; echo "$*")" > "$NIGHTLY_JSON_DIR/$sha.json"
  }
  # chk <name> <status> <conclusion-json>
  chk() { printf '{"__typename":"CheckRun","name":"%s","status":"%s","conclusion":%s}' "$1" "$2" "$3"; }
  # live <name> <want> <sha>...: want is a verdict, or no-verdict (exit 3, empty stdout)
  live() {
    local name="$1" want="$2" got rc=0
    shift 2
    cases=$((cases + 1))
    got="$(pick live_state "$@")" || rc=$?
    if [ "$want" = no-verdict ]; then
      if [ "$rc" -eq 3 ] && [ -z "$got" ]; then echo "PASS $name -> no verdict (rc 3)"; else echo "FAIL $name: want no verdict, got '$got' rc $rc"; fails=$((fails + 1)); fi
    elif [ "$rc" -eq 0 ] && [ "$got" = "$want" ]; then echo "PASS $name -> $got"
    else echo "FAIL $name: want $want got '$got' rc $rc"; fails=$((fails + 1)); fi
  }

  put h6 "$(chk 'ci / gate' COMPLETED '"SUCCESS"')" "$(chk other COMPLETED '"FAILURE"')"
  put p6 "$(chk 'ci / gate' COMPLETED '"SUCCESS"')"
  live "6 HEAD gate green beside a failed sibling builds HEAD" h6 h6 p6
  put h7 "$(chk 'ci / gate' IN_PROGRESS null)"
  put p7 "$(chk 'ci / gate' COMPLETED '"SUCCESS"')"
  live "7 HEAD gate still running is ci-pending" ci-pending h7 p7
  put h8 "$(chk 'ci / gate' COMPLETED '"FAILURE"')"
  put p8 "$(chk 'ci / gate' COMPLETED '"SUCCESS"')"
  live "8 red gate falls back to newest verified green" p8 h8 p8
  put h9 "$(chk 'ci / gate' COMPLETED '"SUCCESS"')"
  put p9 "$(chk 'ci / gate' COMPLETED '"SUCCESS"')"
  GH_FAIL_SHA=h9 live "9 failed HEAD read is no verdict, not the parent" no-verdict h9 p9

  unset -f gh
  echo "nightly_green_sha self-test: $cases case(s), $fails failure(s)"
  [ "$fails" -eq 0 ]
}

[ "$#" -ge 1 ] || usage
if [ "$1" = "--self-test" ]; then self_test; exit $?; fi

HEAD_SHA="$1"; shift
REPO="${GITHUB_REPOSITORY:-paiml/aprender}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --repo) REPO="${2:?--repo needs O/R}"; shift 2 ;;
    --window) WINDOW="${2:?--window needs N}"; shift 2 ;;
    *) usage ;;
  esac
done

case "$WINDOW" in ''|*[!0-9]*|0) echo "::error::--window must be a positive integer" >&2; exit 2 ;; esac
mapfile -t COMMITS < <(git rev-list --first-parent -n "$WINDOW" "$HEAD_SHA")
[ "${#COMMITS[@]}" -gt 0 ] || { echo "::error::no commits reachable from $HEAD_SHA" >&2; exit 2; }
pick live_state "${COMMITS[@]}"
