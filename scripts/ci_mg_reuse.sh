#!/usr/bin/env bash
# ci_mg_reuse.sh -- may a merge_group run REUSE the PR head's green x86-main,
# determinism and mac-check instead of re-running them? (T43, Refs #4678)
#
# WHY. On five consecutive merges the merge_group commit's tree was byte-identical
# to the PR head's, and on four of them the head had already passed all three jobs:
# 131.5 of the 163.5 runner-min those jobs spent in the queue repeated a green on
# the same tree. The fifth (#4655) is why the key reads the head's JOB, never "the
# head was tested": its head x86-main FAILED and the merge_group run was its first
# green. That merge is the planted must-run row of the case table below.
#
# THE KEY (contracts/apr-required-checks-v1.yaml, equation t43_merge_group_reuse_key).
# A job is reused only when every one of these is READ, from git or the API:
#   K1  the queue head M has exactly one parent, and it is the queue base B
#   K2  B has exactly one parent: main moves only by squash commits
#   K3  B is an ancestor of the PR head H
#   K4  M^{tree} == H^{tree}: the queue tests exactly the tree the head tested
#   K5  the newest ci.yml pull_request run on H is completed; the run and job
#       lists are complete (no unread page), and every job is that run's, on H
#   K6  the same-named job succeeded there. x86-main and determinism are ONE unit:
#       determinism-compare waits on x86-main's X64 artifact and the gate reads
#       both jobs' section results, so they are reused together, and only when
#       the head run's `gate` and `ci / gate` succeeded too. mac-check stands alone.
#       (Q6 quorum, C324: mac-check left ci.yml for nightly.yml. Its `mac` key is still
#       computed, and its rows still pin it, but no ci.yml job reads it.)
# Why K1-K3 make the head run's origin/main comparand equal B: H contains B, so
# every run on H started after B was on main; B was main's tip when the queue
# entry was cut, and main only moves forward. So main's tip was B for the whole
# head run, and the ratchets that compare against origin/main compared against B.
# Anything not proven -- a failed or partial lookup included -- answers 0, i.e.
# run the job (L25). The RustSec advisory steps are never reused (their input
# changes with no commit): ci.yml's x86-main-advisories job runs them whenever
# x86-main is skipped.
#
#   ci_mg_reuse.sh decide  --event E --queue-head M --base B --pr-head H
#                          --runs FILE --jobs FILE [--repo-root DIR]
#   ci_mg_reuse.sh resolve --event E --ref QUEUE_REF --queue-head M --base B
#                          --repo OWNER/NAME [--repo-root DIR]   (3 gh api calls)
#   ci_mg_reuse.sh decide-push  --event E --ref REF --sha S --before P
#                          --runs FILE --jobs FILE [--repo-root DIR]
#   ci_mg_reuse.sh resolve-push --event E --ref REF --sha S --before P
#                          --repo OWNER/NAME [--repo-root DIR]   (2 gh api calls)
#   ci_mg_reuse.sh --self-test [--workflow FILE]
# decide/resolve print x86= det= mac= cite= pr_head= reason= and exit 0; 2 is usage.
# Each refusal line carries `# R:<id>`: the mutation harness drops it, and the
# case table must then go RED.
set -uo pipefail
SCRATCH=(); trap 'rm -rf -- "${SCRATCH[@]}"' EXIT  # PMAT-6647: scratch dies with the script

CI_WORKFLOW_PATH=".github/workflows/ci.yml"
PRH=""

emit() { printf 'x86=%s\ndet=%s\nmac=%s\ncite=%s\npr_head=%s\nreason=%s\nwt=%s\nwt_cite=%s\n' "$1" "$2" "$3" "$4" "$5" "$6" "${7:-0}" "${8:-}"; }
refuse() { emit 0 0 0 "" "$PRH" "$1"; }
usage() { echo "usage: ci_mg_reuse.sh decide|resolve|decide-push|resolve-push [opts] | --self-test [--workflow FILE]" >&2; exit 2; }

# The newest ci.yml pull_request run on $2 in runs file $1: "id<TAB>status<TAB>attempt".
pick_run() {
  jq -r --arg h "$2" --arg p "$CI_WORKFLOW_PATH" '
    [.workflow_runs[]? | select(.path == $p and .event == "pull_request" and .head_sha == $h)]
    | sort_by([.created_at, .id]) | last // empty
    | "\(.id)\t\(.status)\t\(.run_attempt // 1)"' "$1" 2> /dev/null
}

# The conclusion of the ONE job named $2 in jobs file $1; any other count is not success.
concl() {
  jq -r --arg n "$2" '[.jobs[]? | select(.name == $n)]
    | if length == 1 then (.[0].conclusion // "none") else "count=\(length)" end' "$1" 2> /dev/null
}

# The matrix jobs `workspace-test-shard (N, M)` in jobs file $1: prints "<count> <not-success count> <M>", M = the shard total every
# name agrees on (0 if they disagree). A draft PR run (or a reused one) has green `workspace-test` and NO such jobs (#5885 lane-b).
shards() {
  jq -r '[.jobs[]? | select(.name | test("^workspace-test-shard \\([0-9]+, [0-9]+\\)$"))] as $s
    | ($s | map(.name | capture(", (?<m>[0-9]+)\\)$").m | tonumber) | unique) as $m
    | "\($s | map(.name) | unique | length) \($s | map(select(.conclusion != "success")) | length) \(if ($m | length) == 1 then ($m | first) else 0 end)"' "$1" 2> /dev/null || echo "0 1 0"
}

decide() {
  local ev="" m="" b="" h="" runs="" jobs="" root="."
  while [ $# -gt 0 ]; do
    case "$1" in
      --event) ev="${2-}" ;;
      --queue-head) m="${2-}" ;;
      --base) b="${2-}" ;;
      --pr-head) h="${2-}" ;;
      --runs) runs="${2-}" ;;
      --jobs) jobs="${2-}" ;;
      --repo-root) root="${2-}" ;;
      *) echo "ci_mg_reuse: unknown argument '$1'" >&2; return 2 ;;
    esac
    shift 2 || return 2
  done
  PRH="$h"
  [ "$ev" = merge_group ] || { refuse "event '$ev' is not merge_group: nothing to reuse"; return 0; } # R:event
  local mp bp B tm th mpa bpa
  mp=$(git -C "$root" rev-list --parents -n 1 "$m" 2> /dev/null)
  read -r -a mpa <<< "$mp"
  B=$(git -C "$root" rev-parse --verify --quiet "$b^{commit}" 2> /dev/null)
  [ "${#mpa[@]}" -eq 2 ] || { refuse "K1: the queue head has $(( ${#mpa[@]} > 0 ? ${#mpa[@]} - 1 : 0 )) parents (or is not in this clone), not 1"; return 0; } # R:k1-one-parent
  [ -n "$B" ] && [ "${mpa[1]}" = "$B" ] || { refuse "K1: the queue head's parent ${mpa[1]:0:10} is not the base '${b:0:10}'"; return 0; } # R:k1-parent-is-base
  bp=$(git -C "$root" rev-list --parents -n 1 "$B" 2> /dev/null)
  read -r -a bpa <<< "$bp"
  [ "${#bpa[@]}" -eq 2 ] || { refuse "K2: the base ${B:0:10} is not a single-parent (squash) commit"; return 0; } # R:k2-base-squash
  git -C "$root" merge-base --is-ancestor "$B" "$h" 2> /dev/null || { refuse "K3: the base ${B:0:10} is not an ancestor of the PR head '${h:0:10}'"; return 0; } # R:k3-ancestor
  tm=$(git -C "$root" rev-parse --verify --quiet "$m^{tree}" 2> /dev/null)
  th=$(git -C "$root" rev-parse --verify --quiet "$h^{tree}" 2> /dev/null)
  [ -n "$tm" ] && [ "$tm" = "$th" ] || { refuse "K4: queue tree ${tm:0:10} != PR head tree ${th:0:10}"; return 0; } # R:k4-tree
  h=$(git -C "$root" rev-parse --verify --quiet "$h^{commit}" 2> /dev/null)
  PRH="$h"
  jq -e '(.total_count // -1) == ([.workflow_runs[]?] | length)' "$runs" > /dev/null 2>&1 || { refuse "K5: the run list for the PR head is unreadable or has an unread page"; return 0; } # R:k5-runs-complete
  local rid st att
  IFS=$'\t' read -r rid st att <<< "$(pick_run "$runs" "$h")"
  [ "$st" = completed ] || { refuse "K5: the newest ci.yml pull_request run on the PR head is '${st:-absent}' (run ${rid:-none})"; return 0; } # R:k5-completed
  jq -e '(.total_count // -1) == ([.jobs[]?] | length)' "$jobs" > /dev/null 2>&1 || { refuse "K5: the job list of run $rid is unreadable or has an unread page"; return 0; } # R:k5-jobs-complete
  jq -e --arg id "$rid" --arg h "$h" '([.jobs[]?] | length) > 0 and all(.jobs[]; (.run_id | tostring) == $id and .head_sha == $h)' "$jobs" > /dev/null 2>&1 || { refuse "K5: the job list is not run $rid's on the PR head"; return 0; } # R:k5-jobs-run
  local why="" x mc
  [ "$(concl "$jobs" x86-main)" = success ] || why="${why:+$why; }x86-main is $(concl "$jobs" x86-main)" # R:k6-x86
  [ "$(concl "$jobs" determinism)" = success ] || why="${why:+$why; }determinism is $(concl "$jobs" determinism)" # R:k6-det
  [ "$(concl "$jobs" gate)" = success ] || why="${why:+$why; }gate is $(concl "$jobs" gate)" # R:k6-gate
  [ "$(concl "$jobs" 'ci / gate')" = success ] || why="${why:+$why; }ci / gate is $(concl "$jobs" 'ci / gate')" # R:k6-cigate
  x=1
  [ -z "$why" ] || x=0
  # T43b (#5884, operator 16:28Z #3): workspace-test is its own unit. K1-K5 held, so the queue entry's tree IS the tree
  # the head's run tested; reuse that run's `workspace-test` verdict (it is the Σ-executed fan-in over every shard).
  # Not tied to x86-main/determinism: a red x86-main on the head does not make a green workspace-test stale.
  wt=0
  # wt=1 needs the verdict green AND >=1 shard job, all success: a draft run is green with zero shards (#5885 lane-b).
  read -r nsh nbad msh <<< "$(shards "$jobs")"
  wcite="run $rid attempt $att on ${h:0:10}"
  # ...and EVERY shard of the matrix is present: (N, M) names must agree on M and number M (a partial list is not a run).
  [ "$(concl "$jobs" workspace-test)" = success ] && [ "${msh:-0}" -ge 1 ] 2> /dev/null && [ "${nsh:-0}" = "${msh:-0}" ] && [ "${nbad:-1}" = 0 ] && wt=1 # R:k6-wt-all-shards
  # ...and the run owed and ran a test suite: a receipt-reuse PR run (#5850 tier=reuse) skips the test step, so its 12/12 shards are green over ZERO tests;
  # `workspace-test-ran` runs only when the tier is not reuse, so only a run that tested the tree may be cited.
  [ "$(concl "$jobs" workspace-test-ran)" = success ] || wt=0 # R:k6-wt-ran
  # a reuse with nothing to cite is not a reuse
  [[ "$wcite" =~ ^run\ [0-9]+\ attempt\ [0-9]+\ on\ [0-9a-f]{10}$ ]] || wt=0 # R:k6-wt-cite
  # #7273: a pull_request run of workspace-test cannot run the cross-shard Σ-executed (its checkout and artifact download are barred on the PR spot pool, falsification_pr_spot_labels.rs), so citing it would skip Σ on the queue entry: the queue runs the shards and Σ itself.
  wt=0 # R:k6-wt-no-sigma-on-pr
  mc=1
  [ "$(concl "$jobs" mac-check)" = success ] || mc=0 # R:k6-mac
  emit "$x" "$x" "$mc" "run $rid attempt $att on ${h:0:10}" "$h" \
    "K1-K5 hold; x86-main+determinism: $([ "$x" = 1 ] && echo reuse || echo "run ($why)"); mac-check: $([ "$mc" = 1 ] && echo reuse || echo "run ($(concl "$jobs" mac-check))"); workspace-test: $([ "$wt" = 1 ] && echo reuse || echo "run ($(concl "$jobs" workspace-test))")" \
    "$wt" "$([ "$wt" = 1 ] && echo "$wcite")"
}

# The queue-entry override, FORCED: drop whatever decide said for these keys (or omitted) and write
# the values explicitly, so a decide that leaves a key out cannot fail open (r6).
force_no_reuse() {
  local in wt=0 wc=""
  in=$(cat)
  # T43b (#5884): workspace-test reuse crosses the override ONLY as exactly wt=1 with its citation; anything else is 0.
  if [ "$(printf '%s\n' "$in" | sed -n 's/^wt=//p' | tail -n 1)" = 1 ]; then
    wt=1
    wc=$(printf '%s\n' "$in" | sed -n 's/^wt_cite=//p' | tail -n 1)
  fi
  { printf '%s\n' "$in" | grep -v -E '^(x86|det|mac|cite|pr_head|wt|wt_cite)=' || true; }
  printf 'x86=0\ndet=0\nmac=0\ncite=\npr_head=\nwt=%s\nwt_cite=%s\n' "$wt" "$wc"
}

resolve() {
  local ev="" ref="" m="" b="" repo="" root="."
  while [ $# -gt 0 ]; do
    case "$1" in
      --event) ev="${2-}" ;;
      --ref) ref="${2-}" ;;
      --queue-head) m="${2-}" ;;
      --base) b="${2-}" ;;
      --repo) repo="${2-}" ;;
      --repo-root) root="${2-}" ;;
      *) echo "ci_mg_reuse: unknown argument '$1'" >&2; return 2 ;;
    esac
    shift 2 || return 2
  done
  [ "$ev" = merge_group ] || { decide --event "$ev"; return; }
  # Every lookup below that fails answers "run it": decide re-reads what it gets.
  local n h w rid
  n=$(printf '%s\n' "$ref" | sed -n 's|^\(refs/heads/\)\{0,1\}gh-readonly-queue/[^/]*/pr-\([0-9][0-9]*\)-.*|\2|p')
  [ -n "$n" ] || { refuse "lookup failed: no PR number in the queue ref '$ref'"; return 0; }
  h=$(gh api "repos/$repo/pulls/$n" --jq .head.sha 2> /dev/null) && [ -n "$h" ] || { refuse "lookup failed: repos/$repo/pulls/$n"; return 0; }
  PRH="$h"
  git -C "$root" cat-file -e "$h^{commit}" 2> /dev/null \
    || git -C "$root" fetch --quiet --no-tags origin "+refs/pull/$n/head" > /dev/null 2>&1 || true
  w=$(mktemp -d "${TMPDIR:-/tmp}/mg-reuse.XXXXXX") || { refuse "lookup failed: no temp dir"; return 0; }
  SCRATCH+=("$w")
  if ! gh api "repos/$repo/actions/runs?head_sha=$h&event=pull_request&per_page=100" > "$w/runs.json" 2> /dev/null; then
    refuse "lookup failed: the PR head's runs"; rm -rf "${w:?}"; return 0
  fi
  IFS=$'\t' read -r rid _ _ <<< "$(pick_run "$w/runs.json" "$h")"
  if [ -z "$rid" ] || ! gh api "repos/$repo/actions/runs/$rid/jobs?filter=latest&per_page=100" > "$w/jobs.json" 2> /dev/null; then
    refuse "lookup failed: the jobs of run '${rid:-none}'"; rm -rf "${w:?}"; return 0
  fi
  # 20X sign-off r2: the PR head ran the QUICK pool, so a queue entry never skips x86-main or
  # determinism on its green and cites nothing: x86=0 det=0 cite= pr_head= whatever decide said.
  # mac-check is not reused either (mac=0): the queue entry runs it itself. This is the ONE place the override lives (this sed over decide, then pinned by the resolve rows in --self-test).
  local rc=0 res
  res=$(decide --event "$ev" --queue-head "$m" --base "$b" --pr-head "$h" \
    --runs "$w/runs.json" --jobs "$w/jobs.json" --repo-root "$root") || rc=$?
  rm -rf "${w:?}"
  [ "$rc" -eq 0 ] || return "$rc"
  force_no_reuse <<< "$res"
}

# ---------------------------------------------------------------- the push arm
# The merge queue tests a commit S, then fast-forwards main to S, and the push run on main used to
# re-run x86-main and determinism on S in full. decide-push lets the push run reuse the queue run's
# result instead, the same way workspace-test already does (T36), and only when that queue run was
# a REAL run of both jobs, never itself a reuse. Every key is READ from git or the API:
#   P1  the event is a push to refs/heads/main
#   P2  S has exactly one parent B, and the push moved main from B (before = B): one squash commit
#   P3  the run and job lists are complete; the newest ci.yml merge_group run on S is completed, its
#       queue branch names B as its base, and every job is that run's, on S
#   P4  that run's x86-main, determinism, gate and `ci / gate` each succeeded (one job of that
#       name), and its x86-main-advisories was skipped: the queue's own mg-reuse said "run", so
#       x86-main and determinism ran there for real. A queue run that reused them cites nothing.
# mac-check is never reused on a push. Anything not proven answers 0 and the jobs run (L25).
# Each refusal ends in a `# R-<NAME>` marker: scripts/check_ci_push_reuse.sh --self-test deletes
# it, and that table must then go RED.

# The newest ci.yml merge_group run on $2 in runs file $1: "id<TAB>status<TAB>attempt<TAB>branch".
pick_mg_run() {
  jq -r --arg h "$2" --arg p "$CI_WORKFLOW_PATH" '
    [.workflow_runs[]? | select(.path == $p and .event == "merge_group" and .head_sha == $h)]
    | sort_by([.created_at, .id]) | last // empty
    | "\(.id)\t\(.status)\t\(.run_attempt // 1)\t\(.head_branch // "")"' "$1" 2> /dev/null
}

decide_push() {
  local ev="" ref="" s="" before="" runs="" jobs="" root="."
  while [ $# -gt 0 ]; do
    case "$1" in
      --event) ev="${2-}" ;;
      --ref) ref="${2-}" ;;
      --sha) s="${2-}" ;;
      --before) before="${2-}" ;;
      --runs) runs="${2-}" ;;
      --jobs) jobs="${2-}" ;;
      --repo-root) root="${2-}" ;;
      *) echo "ci_mg_reuse: unknown argument '$1'" >&2; return 2 ;;
    esac
    shift 2 || return 2
  done
  PRH=""
  [ "$ev" = push ] && [ "$ref" = refs/heads/main ] || { refuse "P1: event '$ev' on '$ref' is not a push to main"; return 0; } # R-PUSHMAIN
  local S sp spa B P
  S=$(git -C "$root" rev-parse --verify --quiet "$s^{commit}" 2> /dev/null)
  [ -n "$S" ] || { refuse "P2: the pushed commit '${s:0:10}' is not in this clone"; return 0; }  # unmarked: an absent commit also fails R-PUSHPARENT
  sp=$(git -C "$root" rev-list --parents -n 1 "$S" 2> /dev/null)
  read -r -a spa <<< "$sp"
  [ "${#spa[@]}" -eq 2 ] || { refuse "P2: the pushed commit ${S:0:10} is not a single-parent (squash) commit"; return 0; } # R-PUSHPARENT
  B="${spa[1]}"
  P=$(git -C "$root" rev-parse --verify --quiet "$before^{commit}" 2> /dev/null)
  [ -n "$P" ] && [ "$P" = "$B" ] || { refuse "P2: the push moved main from '${before:0:10}', not from ${S:0:10}'s parent ${B:0:10}"; return 0; } # R-PUSHBEFORE
  jq -e '(.total_count // -1) == ([.workflow_runs[]?] | length)' "$runs" > /dev/null 2>&1 || { refuse "P3: the merge_group run list for ${S:0:10} is unreadable or has an unread page"; return 0; } # R-PUSHRUNS
  local rid st att br
  IFS=$'\t' read -r rid st att br <<< "$(pick_mg_run "$runs" "$S")"
  [ "$st" = completed ] || { refuse "P3: the newest ci.yml merge_group run on ${S:0:10} is '${st:-absent}' (run ${rid:-none})"; return 0; } # R-PUSHDONE
  case "$br" in gh-readonly-queue/main/pr-[0-9]*-"$B") ;; *) refuse "P3: merge_group run $rid's queue branch '$br' does not name base ${B:0:10}"; return 0 ;; esac # R-PUSHQBASE
  jq -e '(.total_count // -1) == ([.jobs[]?] | length)' "$jobs" > /dev/null 2>&1 || { refuse "P3: the job list of run $rid is unreadable or has an unread page"; return 0; } # R-PUSHJOBS
  jq -e --arg id "$rid" --arg h "$S" '([.jobs[]?] | length) > 0 and all(.jobs[]; (.run_id | tostring) == $id and .head_sha == $h)' "$jobs" > /dev/null 2>&1 || { refuse "P3: the job list is not run $rid's on ${S:0:10}"; return 0; } # R-PUSHJOBRUN
  local why=""
  [ "$(concl "$jobs" x86-main)" = success ] || why="${why:+$why; }x86-main is $(concl "$jobs" x86-main)" # R-PUSHX
  [ "$(concl "$jobs" determinism)" = success ] || why="${why:+$why; }determinism is $(concl "$jobs" determinism)" # R-PUSHDET
  [ "$(concl "$jobs" gate)" = success ] || why="${why:+$why; }gate is $(concl "$jobs" gate)" # R-PUSHGATE
  [ "$(concl "$jobs" 'ci / gate')" = success ] || why="${why:+$why; }ci / gate is $(concl "$jobs" 'ci / gate')" # R-PUSHCIGATE
  [ "$(concl "$jobs" x86-main-advisories)" = skipped ] || why="${why:+$why; }x86-main-advisories is $(concl "$jobs" x86-main-advisories), so the queue run reused rather than ran" # R-PUSHREAL
  [ -z "$why" ] || { refuse "P4: merge_group run $rid on ${S:0:10}: $why"; return 0; }
  emit 1 1 0 "merge_group run $rid attempt $att on ${S:0:10}" "" \
    "P1-P4 hold: merge_group run $rid ran x86-main + determinism on this very commit and both passed; mac-check: run (never reused on a push)"
}

resolve_push() {
  local ev="" ref="" s="" before="" repo="" root="."
  while [ $# -gt 0 ]; do
    case "$1" in
      --event) ev="${2-}" ;;
      --ref) ref="${2-}" ;;
      --sha) s="${2-}" ;;
      --before) before="${2-}" ;;
      --repo) repo="${2-}" ;;
      --repo-root) root="${2-}" ;;
      *) echo "ci_mg_reuse: unknown argument '$1'" >&2; return 2 ;;
    esac
    shift 2 || return 2
  done
  PRH=""
  [ "$ev" = push ] && [ "$ref" = refs/heads/main ] || { decide_push --event "$ev" --ref "$ref"; return; }
  [[ $s =~ ^[0-9a-f]{40}$ ]] || { refuse "lookup failed: '$s' is not a 40-hex sha"; return 0; } # R-PUSHSHAFORM
  # Two API calls. Every lookup that fails answers "run it": decide-push re-reads what it gets.
  # A failing call can still print a body, so only its exit status says it failed.
  local w rid rc
  w=$(mktemp -d "${TMPDIR:-/tmp}/mg-reuse.XXXXXX") || { refuse "lookup failed: no temp dir"; return 0; }
  SCRATCH+=("$w")
  gh api "repos/$repo/actions/runs?head_sha=$s&event=merge_group&per_page=100" > "$w/runs.json" 2> /dev/null; rc=$?
  [ "$rc" -eq 0 ] || { refuse "lookup failed: the merge_group runs on ${s:0:10}"; rm -rf "${w:?}"; return 0; } # R-PUSHRUNSAPI
  IFS=$'\t' read -r rid _ _ _ <<< "$(pick_mg_run "$w/runs.json" "$s")"
  [ -n "$rid" ] || { refuse "lookup failed: no ci.yml merge_group run on ${s:0:10}"; rm -rf "${w:?}"; return 0; }
  gh api "repos/$repo/actions/runs/$rid/jobs?filter=latest&per_page=100" > "$w/jobs.json" 2> /dev/null; rc=$?
  [ "$rc" -eq 0 ] || { refuse "lookup failed: the jobs of merge_group run $rid"; rm -rf "${w:?}"; return 0; } # R-PUSHJOBSAPI
  decide_push --event "$ev" --ref "$ref" --sha "$s" --before "$before" \
    --runs "$w/runs.json" --jobs "$w/jobs.json" --repo-root "$root"
  rm -rf "${w:?}"
}

# ---------------------------------------------------------------- case table
# The jobs of run 37040341824, #4655's only PR-head run (db86acf021), from the API: two GPU-host leg job names
# replaced (the key never reads them), and the workspace-test-shard names rewritten from the run's old names to the
# live matrix form "workspace-test-shard (N, M)" (MG run 39666213701), so this is NOT verbatim. The verdict shape is
# the planted one: x86-main failed while gate and ci / gate passed.
PLANTED_4655_JOBS=$'gpu-touched\tsuccess\nmutants-table-scope\tsuccess\ndeterminism\tsuccess\nworkspace-test-shard (1, 4)\tsuccess\nmac-check\tsuccess\nworkspace-test-shard (3, 4)\tsuccess\nworkspace-test-shard (2, 4)\tsuccess\nx86-main\tfailure\nmutants-table\tskipped\nmutants-shard\tskipped\ngpu-host-leg-a\tsuccess\ngpu-host-leg-b\tsuccess\nworkspace-test\tsuccess\nci / gate\tsuccess\ngate\tsuccess'
GREEN_JOBS=$'x86-main\tsuccess\ndeterminism\tsuccess\nmac-check\tsuccess\nworkspace-test\tsuccess\nci / gate\tsuccess\ngate\tsuccess'

# jobs_json HEAD RUN_ID EXTRA_TOTAL < "name<TAB>conclusion" lines
jobs_json() {
  jq -R -s --arg h "$1" --argjson rid "$2" --argjson extra "$3" '
    [split("\n")[] | select(length > 0) | split("\t")
     | {name: .[0], conclusion: .[1], status: "completed", run_id: $rid, head_sha: $h}]
    | {total_count: (length + $extra), jobs: .}'
}
# run_obj ID HEAD STATUS [PATH] [EVENT] [CREATED]
run_obj() {
  jq -n --argjson id "$1" --arg h "$2" --arg s "$3" --arg p "${4:-$CI_WORKFLOW_PATH}" \
    --arg e "${5:-pull_request}" --arg c "${6:-2026-10-01T00:00:00Z}" \
    '{id: $id, path: $p, event: $e, status: $s, head_sha: $h, run_attempt: 1, created_at: $c}'
}
# runs_json EXTRA_TOTAL < run objects
runs_json() { jq -s --argjson extra "$1" '{total_count: (length + $extra), workflow_runs: .}'; }

kv() { printf '%s\n' "$2" | sed -n "s/^$1=//p"; }

self_test() {
  local wf="$CI_WORKFLOW_PATH"
  [ "${1-}" = --workflow ] && wf="${2-}"
  local T pass=0 fail=0
  T=$(mktemp -d "${TMPDIR:-/tmp}/mg-reuse-st.XXXXXX") || return 1
  SCRATCH+=("$T")
  local R="$T/r"
  git init -q "$R" || return 1
  gc() { git -C "$R" -c core.hooksPath=/dev/null -c user.name=t -c user.email=t@example.invalid "$@"; }
  ct() { gc commit-tree "$@"; }
  echo 0 > "$R/f"; gc add f; gc commit -q -m r0
  local R0 A B H X BM H2 B2 M M_TWO M_TREE M_K3 M_K2
  R0=$(gc rev-parse HEAD)
  echo a > "$R/f"; gc commit -q -am a; A=$(gc rev-parse HEAD)
  echo b > "$R/f"; gc commit -q -am b; B=$(gc rev-parse HEAD)
  echo h > "$R/g"; gc add g; gc commit -q -m h; H=$(gc rev-parse HEAD)
  X=$(ct -p "$R0" -m x "$R0^{tree}")
  BM=$(ct -p "$A" -p "$X" -m merge-base "$B^{tree}")
  H2=$(ct -p "$BM" -m h2 "$H^{tree}")
  B2=$(ct -p "$A" -m b2 "$B^{tree}")
  M=$(ct -p "$B" -m queue "$H^{tree}")
  M_TWO=$(ct -p "$B" -p "$H" -m queue2 "$H^{tree}")
  M_TREE=$(ct -p "$B" -m queue3 "$B^{tree}")
  M_K3=$(ct -p "$B2" -m queue4 "$H^{tree}")
  M_K2=$(ct -p "$BM" -m queue5 "$H2^{tree}")
  local F="$T/fx"; mkdir -p "$F"
  run_obj 1001 "$H" completed | runs_json 0 > "$F/runs.ok"
  jobs_json "$H" 1001 0 <<< "$GREEN_JOBS" > "$F/jobs.ok"
  jobs_json "$H" 1002 0 <<< "$GREEN_JOBS" > "$F/jobs.running"
  run_obj 1001 "$H2" completed | runs_json 0 > "$F/runs.h2"
  jobs_json "$H2" 1001 0 <<< "$GREEN_JOBS" > "$F/jobs.h2"
  run_obj 37040341824 "$H" completed | runs_json 0 > "$F/runs.4655"
  jobs_json "$H" 37040341824 0 <<< "$PLANTED_4655_JOBS" > "$F/jobs.4655"
  { run_obj 1001 "$H" completed; run_obj 1002 "$H" in_progress "" "" 2026-10-02T00:00:00Z; } | runs_json 0 > "$F/runs.newer-running"
  run_obj 1001 "$H" completed | runs_json 1 > "$F/runs.partial"
  run_obj 1001 "$H" completed .github/workflows/other.yml | runs_json 0 > "$F/runs.otherwf"
  run_obj 1001 "$H" completed "" push | runs_json 0 > "$F/runs.push"
  jobs_json "$H" 1001 1 <<< "$GREEN_JOBS" > "$F/jobs.partial"
  jobs_json "$H" 999 0 <<< "$GREEN_JOBS" > "$F/jobs.otherrun"
  jobs_json "$B" 1001 0 <<< "$GREEN_JOBS" > "$F/jobs.otherhead"
  printf '{"total_count":0,"jobs":[]}\n' > "$F/jobs.empty"
  printf 'not json\n' > "$F/garbage"
  local name
  for name in determinism gate 'ci / gate' mac-check; do
    sed "s|^$name	success\$|$name	failure|" <<< "$GREEN_JOBS" | jobs_json "$H" 1001 0 > "$F/jobs.fail-${name//[ \/]/_}"
  done
  sed '/^determinism	/d' <<< "$GREEN_JOBS" | jobs_json "$H" 1001 0 > "$F/jobs.no-det"
  { cat <<< "$GREEN_JOBS"; printf 'x86-main\tsuccess\n'; } | jobs_json "$H" 1001 0 > "$F/jobs.dup-x86"

  row() { # row NAME "x86 det mac" decide-args...
    local n="$1" want="$2" out got; shift 2
    out=$(decide "$@" --repo-root "$R")
    got="$(kv x86 "$out") $(kv det "$out") $(kv mac "$out")"
    if [ "$got" = "$want" ]; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL $n: want '$want' got '$got' -- $(kv reason "$out")"; fi
  }
  dr() { local n="$1" want="$2" ev="$3" m="$4" b="$5" h="$6" r="$7" j="$8"
    row "$n" "$want" --event "$ev" --queue-head "$m" --base "$b" --pr-head "$h" --runs "$F/$r" --jobs "$F/$j"; }

  dr planted-4655-must-run      "0 0 1" merge_group "$M" "$B" "$H" runs.4655 jobs.4655
  dr positive-reuse             "1 1 1" merge_group "$M" "$B" "$H" runs.ok jobs.ok
  dr positive-short-shas        "1 1 1" merge_group "${M:0:12}" "${B:0:12}" "${H:0:12}" runs.ok jobs.ok
  dr regress-pull_request       "0 0 0" pull_request "$M" "$B" "$H" runs.ok jobs.ok
  dr regress-push               "0 0 0" push "$M" "$B" "$H" runs.ok jobs.ok
  dr regress-empty-event        "0 0 0" "" "$M" "$B" "$H" runs.ok jobs.ok
  dr k1-two-parent-queue-head   "0 0 0" merge_group "$M_TWO" "$B" "$H" runs.ok jobs.ok
  dr k1-base-not-the-parent     "0 0 0" merge_group "$M" "$A" "$H" runs.ok jobs.ok
  dr k1-queue-head-absent       "0 0 0" merge_group 0123456789abcdef0123456789abcdef01234567 "$B" "$H" runs.ok jobs.ok
  dr k1-base-empty              "0 0 0" merge_group "$M" "" "$H" runs.ok jobs.ok
  dr k2-base-is-a-merge         "0 0 0" merge_group "$M_K2" "$BM" "$H2" runs.h2 jobs.h2
  dr k3-base-not-ancestor       "0 0 0" merge_group "$M_K3" "$B2" "$H" runs.ok jobs.ok
  dr k3-pr-head-absent          "0 0 0" merge_group "$M" "$B" 0123456789abcdef0123456789abcdef01234567 runs.ok jobs.ok
  dr k4-tree-differs            "0 0 0" merge_group "$M_TREE" "$B" "$H" runs.ok jobs.ok
  dr k5-newest-run-in-progress  "0 0 0" merge_group "$M" "$B" "$H" runs.newer-running jobs.ok
  dr k5-in-progress-own-jobs    "0 0 0" merge_group "$M" "$B" "$H" runs.newer-running jobs.running
  dr k5-run-list-unread-page    "0 0 0" merge_group "$M" "$B" "$H" runs.partial jobs.ok
  dr k5-only-other-workflow     "0 0 0" merge_group "$M" "$B" "$H" runs.otherwf jobs.ok
  dr k5-only-push-run           "0 0 0" merge_group "$M" "$B" "$H" runs.push jobs.ok
  dr k5-runs-garbage            "0 0 0" merge_group "$M" "$B" "$H" garbage jobs.ok
  dr k5-job-list-unread-page    "0 0 0" merge_group "$M" "$B" "$H" runs.ok jobs.partial
  dr k5-jobs-of-another-run     "0 0 0" merge_group "$M" "$B" "$H" runs.ok jobs.otherrun
  dr k5-jobs-on-another-head    "0 0 0" merge_group "$M" "$B" "$H" runs.ok jobs.otherhead
  dr k5-jobs-empty              "0 0 0" merge_group "$M" "$B" "$H" runs.ok jobs.empty
  dr k5-jobs-garbage            "0 0 0" merge_group "$M" "$B" "$H" runs.ok garbage
  dr k6-determinism-failed      "0 0 1" merge_group "$M" "$B" "$H" runs.ok jobs.fail-determinism
  dr k6-determinism-missing     "0 0 1" merge_group "$M" "$B" "$H" runs.ok jobs.no-det
  dr k6-head-gate-failed        "0 0 1" merge_group "$M" "$B" "$H" runs.ok jobs.fail-gate
  dr k6-head-ci-gate-failed     "0 0 1" merge_group "$M" "$B" "$H" runs.ok jobs.fail-ci___gate
  dr k6-x86-main-twice          "0 0 1" merge_group "$M" "$B" "$H" runs.ok jobs.dup-x86
  dr k6-mac-failed              "1 1 0" merge_group "$M" "$B" "$H" runs.ok jobs.fail-mac-check

  # T43b (#5884, Noah 16:28Z #3): workspace-test reuse. RED->GREEN falsifier: a changed main must run, an identical tree may skip.
  sed '/^workspace-test	/d' <<< "$GREEN_JOBS" | jobs_json "$H" 1001 0 > "$F/jobs.no-wt"
  # shard job names are the real matrix names, "workspace-test-shard (N, M)" (MG run 39666213701); sh4 N... = those N of 4, success
  sh4() { local n; for n in "$@"; do printf 'workspace-test-shard (%s, 4)\tsuccess\n' "$n"; done; }
  ran() { printf 'workspace-test-ran\t%s\n' "$1"; }
  { cat <<< "$GREEN_JOBS"; sh4 1 2 3 4; ran success; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-ok"
  # the same fully-tested jobs on the other head, so a row whose reason is the K1-K5 key reaches wt=0 for that reason alone
  { cat <<< "$GREEN_JOBS"; sh4 1 2 3 4; ran success; } | jobs_json "$H2" 1001 0 > "$F/jobs.wt-ok-h2"
  { cat <<< "$GREEN_JOBS"; sh4 1 2 3 4; ran skipped; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-receipt"
  { cat <<< "$GREEN_JOBS"; sh4 1 2 3 4; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-noran"
  sed "s|^determinism\tsuccess\$|determinism\tfailure|" <<< "$GREEN_JOBS" | { cat; sh4 1 2 3 4; ran success; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-x86fail"
  { cat <<< "$GREEN_JOBS"; sh4 1 3 4; printf 'workspace-test-shard (2, 4)\tfailure\n'; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-shard-failed"
  { cat <<< "$GREEN_JOBS"; sh4 1 2 3; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-partial"
  { cat <<< "$GREEN_JOBS"; sh4 1 2 3 4; printf 'workspace-test-shard (5, 12)\tsuccess\n'; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-mixed-m"
  run_obj 1001 "$H" completed | jq '.run_attempt = ""' | runs_json 0 > "$F/runs.no-attempt"
  { cat <<< "$GREEN_JOBS"; printf 'workspace-test-shard\tskipped\n'; } | jobs_json "$H" 1001 0 > "$F/jobs.wt-draft"
  sed 's|^workspace-test	success$|workspace-test	failure|' <<< "$GREEN_JOBS" | jobs_json "$H" 1001 0 > "$F/jobs.fail-wt"
  wrow() { # wrow NAME WANT decide-args...
    local n="$1" want="$2" out; shift 2
    out=$(decide "$@" --repo-root "$R")
    if [ "$(kv wt "$out")" = "$want" ]; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL wt-$n: want wt=$want got '$(kv wt "$out")' -- $(kv reason "$out")"; fi
  }
  wd() { local n="$1" want="$2" m="$3" b="$4" h="$5" r="$6" j="$7"
    wrow "$n" "$want" --event merge_group --queue-head "$m" --base "$b" --pr-head "$h" --runs "$F/$r" --jobs "$F/$j"; }
  wd identical-tree-pr-sigma-never-ran-runs 0 "$M" "$B" "$H" runs.ok jobs.wt-ok
  wd draft-run-no-shards-runs   0 "$M" "$B" "$H" runs.ok jobs.wt-draft
  wd receipt-reuse-12of12-green-runs 0 "$M" "$B" "$H" runs.ok jobs.wt-receipt
  wd ran-job-missing-runs       0 "$M" "$B" "$H" runs.ok jobs.wt-noran
  wd greenverdict-zero-shards   0 "$M" "$B" "$H" runs.ok jobs.ok
  wd one-shard-failed-runs      0 "$M" "$B" "$H" runs.ok jobs.wt-shard-failed
  wd partial-shards-runs        0 "$M" "$B" "$H" runs.ok jobs.wt-partial
  wd mixed-shard-totals-runs    0 "$M" "$B" "$H" runs.ok jobs.wt-mixed-m
  wd empty-attempt-no-cite-runs 0 "$M" "$B" "$H" runs.no-attempt jobs.wt-ok
  wd changed-tree-runs          0 "$M_TREE" "$B" "$H" runs.ok jobs.wt-ok
  wd changed-main-not-ancestor  0 "$M_K3" "$B2" "$H" runs.ok jobs.wt-ok
  wd base-is-a-merge-runs       0 "$M_K2" "$BM" "$H2" runs.h2 jobs.wt-ok-h2
  wd head-wt-failed-runs        0 "$M" "$B" "$H" runs.ok jobs.fail-wt
  wd head-wt-missing-runs       0 "$M" "$B" "$H" runs.ok jobs.no-wt
  wd run-in-progress-runs       0 "$M" "$B" "$H" runs.newer-running jobs.wt-ok
  wd head-x86-failed-still-runs 0 "$M" "$B" "$H" runs.ok jobs.wt-x86fail
  wrow push-never-skips         0 --event push --queue-head "$M" --base "$B" --pr-head "$H" --runs "$F/runs.ok" --jobs "$F/jobs.ok"
  # the override passes wt only as exactly 1, with its citation
  local wo
  wo=$(force_no_reuse <<< $'wt=1\nwt_cite=run 7\nx86=1')
  [ "$(kv wt "$wo")|$(kv wt_cite "$wo")|$(kv x86 "$wo")" = "1|run 7|0" ] && pass=$((pass + 1)) || { fail=$((fail + 1)); echo "FAIL wt-override-pass: $wo"; }
  for wo in $'wt=2' $'wt=' $'wt=0\nwt_cite=run 7' $'reason=x'; do
    wo=$(force_no_reuse <<< "$wo")
    [ "$(kv wt "$wo")|$(kv wt_cite "$wo")" = "0|" ] && pass=$((pass + 1)) || { fail=$((fail + 1)); echo "FAIL wt-override-closed: $wo"; }
  done

  # resolve, end to end, through a stub gh serving canned JSON. A failed lookup never reuses.
  local SB="$T/bin"; mkdir -p "$SB"
  cat > "$SB/gh" <<'STUB'
#!/usr/bin/env bash
# A failing call still prints its body (gh api writes an error response to stdout),
# so only the exit status says it failed: a dropped status check is caught.
rc=0
case "$2" in
  repos/o/r/pulls/*) printf '%s\n' "$GH_STUB_HEAD" ;;
  repos/o/r/actions/runs\?*) cat "$GH_STUB_DIR/runs.ok" ;;
  repos/o/r/actions/runs/*/jobs\?*) cat "$GH_STUB_DIR/jobs.ok" ;;
  *) rc=1 ;;
esac
[ -n "${GH_STUB_FAIL:-}" ] && case "$*" in *"$GH_STUB_FAIL"*) exit 1 ;; esac
exit "$rc"
STUB
  chmod +x "$SB/gh"
  rrow() { # rrow NAME "x86 det mac" FAIL_PATTERN HEAD REF
    local n="$1" want="$2" out got
    out=$(PATH="$SB:$PATH" GH_STUB_DIR="$F" GH_STUB_FAIL="$3" GH_STUB_HEAD="$4" \
      resolve --event merge_group --ref "$5" --queue-head "$M" --base "$B" --repo o/r --repo-root "$R")
    got="$(kv x86 "$out") $(kv det "$out") $(kv mac "$out")"
    if [ "$got" = "$want" ]; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL resolve-$n: want '$want' got '$got' -- $(kv reason "$out")"; fi
  }
  local QREF="refs/heads/gh-readonly-queue/main/pr-4655-${B}"
  rrow positive          "0 0 0" ""        "$H" "$QREF"
  rrow short-ref         "0 0 0" ""        "$H" "gh-readonly-queue/main/pr-4655-${B}"
  # r4: "0 0 0" is also what a refusal answers, so the positive rows must prove resolve REACHED decide:
  # decide's own reason (K1-K5 hold ...) is present and no refusal text ("lookup failed", "refus") is.
  for ref in "$QREF" "gh-readonly-queue/main/pr-4655-${B}"; do
    out=$(PATH="$SB:$PATH" GH_STUB_DIR="$F" GH_STUB_FAIL="" GH_STUB_HEAD="$H" resolve --event merge_group --ref "$ref" --queue-head "$M" --base "$B" --repo o/r --repo-root "$R")
    case "$(kv reason "$out")" in
      "K1-K5 hold"*) pass=$((pass + 1)) ;;
      *) fail=$((fail + 1)); echo "FAIL resolve-reached-decide: '$ref' answered 0 0 0 without decide's reason: $(kv reason "$out")" ;;
    esac
  done
  # r7 (a): the override FORCES the five keys, so a decide that omits one cannot fail open.
  local fo
  fo=$(force_no_reuse <<< $'reason=kept\nx86=1\ndet=1')
  if [ "$(kv x86 "$fo")$(kv det "$fo")$(kv mac "$fo")" = "000" ] && [ "$(kv reason "$fo")" = kept ] \
    && [ "$(grep -c -E '^(x86|det|mac|cite|pr_head)=' <<< "$fo")" = 5 ]; then pass=$((pass + 1)); else
    fail=$((fail + 1)); echo "FAIL force-no-reuse: omitted/over-asserted keys not forced: $fo"; fi
  # r7 (b): the "K1-K5 hold" prefix the reached-decide rows key on is emitted by decide() itself.
  local dbody
  dbody=$(sed -n '/^decide() {/,/^}/p' "${BASH_SOURCE[0]}")
  case "$dbody" in
    *'"K1-K5 hold; '*) pass=$((pass + 1)) ;;
    *) fail=$((fail + 1)); echo "FAIL decide-source: decide() no longer emits the K1-K5 hold prefix" ;;
  esac
  # r5: K1-K5 hold is emitted only by decide (above); a refused lookup must NOT carry it.
  out=$(PATH="$SB:$PATH" GH_STUB_DIR="$F" GH_STUB_FAIL="pulls" GH_STUB_HEAD="$H" resolve --event merge_group --ref "$QREF" --queue-head "$M" --base "$B" --repo o/r --repo-root "$R")
  case "$(kv reason "$out")" in
    "K1-K5 hold"*) fail=$((fail + 1)); echo "FAIL refusal carries decide's K1-K5 reason: $(kv reason "$out")" ;;
    *) pass=$((pass + 1)) ;;
  esac
  out=$(PATH="$SB:$PATH" GH_STUB_DIR="$F" GH_STUB_FAIL="" GH_STUB_HEAD="$H" resolve --event merge_group --ref "$QREF" --queue-head "$M" --base "$B" --repo o/r --repo-root "$R")
  if [ -z "$(kv cite "$out")" ] && [ -z "$(kv pr_head "$out")" ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL resolve-no-cite: a queue entry cites no PR head (cite=$(kv cite "$out") pr_head=$(kv pr_head "$out"))"; fi
  rrow no-pr-number      "0 0 0" ""        "$H" "refs/heads/main"
  rrow gh-pulls-fails    "0 0 0" "pulls/"  "$H" "$QREF"
  rrow gh-runs-fails     "0 0 0" "head_sha=" "$H" "$QREF"
  rrow gh-jobs-fails     "0 0 0" "/jobs"   "$H" "$QREF"
  rrow head-unfetchable  "0 0 0" ""        0123456789abcdef0123456789abcdef01234567 "$QREF"

  # The verdict block, run exactly as ci.yml carries it in ci-gate and gate.
  local blocks nb
  blocks=$(awk '/# --- MG-REUSE-VERDICT-BEGIN/{f=1} f{sub(/^ +/, ""); print} /# --- MG-REUSE-VERDICT-END/{f=0}' "$wf" 2> /dev/null)
  nb=$(grep -c 'MG-REUSE-VERDICT-BEGIN' <<< "$blocks")
  local blk; blk=$(awk '/MG-REUSE-VERDICT-BEGIN/{n++} n==1{print} /MG-REUSE-VERDICT-END/ && n==1{exit}' <<< "$blocks")
  if [ "$nb" != 2 ] || [ "$(awk '/MG-REUSE-VERDICT-BEGIN/{n++} n==2{print}' <<< "$blocks")" != "$blk" ]; then
    fail=$((fail + 1)); echo "FAIL verdict-block: want 2 identical copies (ci-gate, gate) in $wf, found $nb"
  fi
  vrow() { # vrow NAME WANT(rc:REUSE) EVT MG MG_X86 MG_DET ADV
    local n="$1" want="$2" got
    got=$(EVT="$3" MG="$4" MG_X86="$5" MG_DET="$6" ADV="$7" MG_CITE=t \
      bash -c 'set -euo pipefail; '"$blk"$'\necho "REUSE=$REUSE"' 2> /dev/null | sed -n 's/^REUSE=//p'; echo ":${PIPESTATUS[0]}")
    got="$(tr -d '\n' <<< "$got")"
    case "$want" in
      1) [ "$got" = "1:0" ] ;;
      0) [ "$got" = "0:0" ] ;;
      red) [ "${got##*:}" != 0 ] ;;
    esac && pass=$((pass + 1)) || { fail=$((fail + 1)); echo "FAIL verdict-$n: want $want got '$got'"; }
  }
  vrow red-mg-reuse-never   red merge_group success 1 1 success
  vrow live-pull_request    0   pull_request skipped "" "" skipped
  vrow live-mg-skipped      0   merge_group skipped "" "" skipped
  vrow live-mg-said-run     0   merge_group success 0 0 skipped
  vrow live-mg-job-failed   0   merge_group failure "" "" skipped
  vrow red-advisories-fail  red merge_group success 1 1 failure
  vrow red-advisories-skip  red merge_group success 1 1 skipped
  vrow red-split-x86-only   red merge_group success 1 0 success
  vrow red-split-det-only   red merge_group success 0 1 skipped
  vrow red-flag-off-event   red pull_request success 1 1 success
  vrow red-mg-failed-flag1  red merge_group failure 1 1 success
  vrow red-advisories-ran-live red merge_group success 0 0 success
  vrow reuse-push-ok        1   push success 1 1 success
  vrow red-push-det-not-1   red push success 1 0 success
  vrow red-push-x86-not-1   red push success 0 1 success
  vrow live-push-said-run   0   push success 0 0 skipped
  vrow live-push-mg-failed  0   push failure "" "" skipped
  vrow live-push-pre-t43    0   push skipped "" "" skipped
  vrow red-push-adv-fail    red push success 1 1 failure
  vrow red-push-adv-skip    red push success 1 1 skipped
  vrow red-push-split       red push success 1 0 success
  vrow red-flag-workflow-dispatch red workflow_dispatch success 1 1 success

  # The wiring: each skip and each refusal is where ci.yml decides it.
  job() { awk -v j="  $1:" '$0 == j {f = 1; next} f && /^  [A-Za-z0-9_-]+:$/ {exit} f' "$wf" 2> /dev/null; }
  wire() { # wire JOB FIXED_STRING
    # Capture, then a here-string: never pipe into grep -q here. grep -q exits on its first
    # match, job's awk takes SIGPIPE (141), and under this file's pipefail the pipeline is
    # 141, a false FAIL though grep matched (scripts/check_no_pipe_into_grep_q.sh).
    local t; t=$(job "$1")
    if grep -qF -- "$2" <<<"$t"; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL wiring: job '$1' lacks: $2"; fi
  }
  wire mg-reuse "if: github.event_name == 'push' && github.ref == 'refs/heads/main'"
  wire mg-reuse 'bash scripts/ci_mg_reuse.sh --self-test'
  wire mg-reuse 'bash scripts/ci_mg_reuse.sh resolve --event "$EVT" --ref "$QREF"'
  wire mg-reuse 'bash scripts/ci_mg_reuse.sh resolve-push --event "$EVT" --ref "$GITHUB_REF" --sha "$GITHUB_SHA" --before "$PBEFORE"'
  wire mg-reuse 'PBEFORE: ${{ github.event.before }}'
  wire mg-reuse-self-test 'bash scripts/ci_mg_reuse.sh --self-test'
  # #7073: the job of the full-run clock asks for its cron by the very string. If the `if:` and `on.schedule` differ, the
  # job is skipped on every tick, its own case table with it, and nothing else turns red. So it is asked here, on every
  # request.
  clock_named() { # clock_named OPS_YML -> 0 iff the `if:` of job full-run names a cron that the file schedules
    local t c; t=$(wf="$1"; job full-run)
    c=$(sed -n "s/^    if: .*github\.event\.schedule == '\([^']*\)'.*/\1/p" <<<"$t")
    [ -n "$c" ] && grep -qxF -- "    - cron: \"$c\"" "$1"
  }
  local ops="${wf%/*}/ops-maintenance.yml"
  if clock_named "$ops"; then pass=$((pass + 1)); else
    fail=$((fail + 1)); echo "FAIL wiring: job full-run of ops-maintenance.yml asks for a cron that on.schedule does not list"; fi
  clockmut() { # clockmut NAME SED_EXPR: the planted fault must change the file and turn the row above red
    sed -E "$2" "$ops" > "$T/clock-mut.yml"
    if ! cmp -s "$ops" "$T/clock-mut.yml" && ! clock_named "$T/clock-mut.yml"; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL mutant $1: the clock's cron row stayed green"; fi
  }
  clockmut clock-cron-moved-the-if-not 's/^    - cron: "41 [^"]*"$/    - cron: "41 1 * * *"/'
  clockmut clock-if-moved-the-cron-not "s/schedule == '41 [^']*'/schedule == '41 1 * * *'/"
  clockmut clock-if-asks-no-schedule "s/github\.event\.schedule == '41 [^']*'/false/"
  wire x86-main 'needs: [mg-reuse]'
  # #7073: coverage runs on a hand start and a v* tag, not on a clock run. The block of x86-main's section step that says
  # which event the sections see, run as ci.yml carries it; it must stand before the sections start.
  wire x86-main 'CLOCK_RUN: ${{ github.event.inputs.clock }}'
  local clk; clk=$(awk '/# --- CLOCK-EVENT-BEGIN/{f=1} f{sub(/^ +/, ""); print} /# --- CLOCK-EVENT-END/{f=0}' "$wf" 2> /dev/null)
  ckrow() { # ckrow NAME EVT CLOCK_RUN WANT: the event name the sections see
    local got; got=$(EVT="$2" CLOCK_RUN="$3" GITHUB_EVENT_NAME="$2" bash -c "set -e; $clk"$'\n''printf %s "$GITHUB_EVENT_NAME"' 2>&1) || got="rc $?"
    if [ -n "$clk" ] && [ "$got" = "$4" ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL $1: the sections see '$got', want '$4'"; fi
  }
  ckrow clock-run-owes-no-coverage workflow_dispatch true schedule
  ckrow hand-start-keeps-coverage workflow_dispatch false workflow_dispatch
  ckrow unset-input-is-a-hand-start workflow_dispatch "" workflow_dispatch
  ckrow tag-push-keeps-coverage push true push
  local before_run; before_run=$(job x86-main); before_run=${before_run%%fat_driver.py run*}
  if [[ $before_run == *"CLOCK-EVENT-END"* ]]; then pass=$((pass + 1)); else
    fail=$((fail + 1)); echo "FAIL wiring: the CLOCK-EVENT block does not stand before x86-main's first section start"; fi
  local x86_if="if: \${{ !cancelled() && needs.mg-reuse.outputs.x86 != '1' && (github.event_name == 'push' || github.event_name == 'schedule' || (github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main')) && github.event.pull_request.draft != true }}"
  wire x86-main "$x86_if"
  wire determinism 'needs: [mg-reuse, x86-main]'  # T42: determinism also waits on x86-main
  local det_if="if: \${{ !cancelled() && needs.mg-reuse.outputs.det != '1' && (github.event_name == 'push' || github.event_name == 'schedule' || (github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main')) && github.event.pull_request.draft != true }}"
  wire determinism "$det_if"
  # Q6 quorum, C324: mac-check is LAB and left ci.yml (nightly.yml now). The `mac` key is
  # still computed above; ci.yml must neither run the job nor export the key.
  if [ -z "$(job mac-check)" ]; then pass=$((pass + 1)); else
    fail=$((fail + 1)); echo "FAIL wiring: ci.yml runs mac-check, a LAB job (Q6 quorum, C324)"; fi
  if grep -qF 'outputs.mac' <<<"$(job mg-reuse)"; then
    fail=$((fail + 1)); echo "FAIL wiring: mg-reuse still exports mac, which no ci.yml job reads"; else pass=$((pass + 1)); fi
  wire x86-main-advisories "if: \${{ !cancelled() && needs.mg-reuse.outputs.x86 == '1' && github.event.pull_request.draft != true }}"
  wire x86-main-advisories "github.event.pull_request.draft != true }}"
  local shard_if="needs.mg-reuse-wt.outputs.wt != '1' && (github.event_name == 'push' || github.event_name == 'schedule' || (github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main')) && github.event.pull_request.draft != true }}"
  wire workspace-test-shard "$shard_if"
  wire pr-light "if: \${{ github.event_name == 'pull_request' && github.event.pull_request.draft != true }}"
  # PMAT-6169: pr-x64 is a variable-selected OPTION; the runs-on line is compared EXACT. PR_LIGHT_POOL == 'pr-x64' picks the
  # X64 pr-x64 pool, anything else (unset, today) keeps the tier2 pool (ci.yml pr-light, PR-only fallback).
  wire pr-light "runs-on: \${{ vars.PR_LIGHT_POOL == 'pr-x64' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"pr-x64\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\",\"docker\"]') }}"
  wire workspace-test 'needs: [workspace-test-shard, mg-reuse-wt, pr-light]'
  wire x86-main-advisories 'advisory_gate.sh"'
  wire x86-main-advisories 'bash scripts/check_deny_exemptions_live.sh'
  wire ci-gate 'MG-REUSE-VERDICT-BEGIN'
  wire ci-gate 'needs: [x86-main, mg-reuse, x86-main-advisories, pr-light, pr-fast]'
  wire gate 'MG-REUSE-VERDICT-BEGIN'
  wire gate 'mg-reuse, x86-main-advisories, mg-reuse-self-test, pr-light, pr-fast]'
  wire gate '[ "$MST" = success ]'
  # #5472 variant: the pr-only label is retired; pull_request and push take the one shared clean-room
  # pool. The merge_group half (this row): x86-main and workspace-test-shard take the mq lane on a
  # merge_group entry and clean-room on every other event, and nothing else is event-conditional.
  # Each row is compared as the EXACT line (trailing comment stripped), so a third state cannot slip in.
  # One check set per repo (decision: #7272 issuecomment-7007305270): a pull_request owes pr-light AND the heavy jobs exactly as a push does.
  # Both directions, run through the real step scripts: a pull_request with the heavy jobs skipped FAILS even when
  # pr-light is green; a merge_group, push, empty or unknown event with the heavy jobs skipped FAILS too; every
  # event with the heavy jobs green PASSES (a pull_request additionally needs pr-light green).
  stepscript() { # stepscript WF JOB -> the job's first `run: |` body, de-indented
    awk -v j="  $2:" '$0 == j {f = 1; next} f && /^  [A-Za-z0-9_-]+:$/ {exit} f' "$1" 2> /dev/null \
      | awk '/^        run: \|$/ {r = 1; next} r && /^      - / {exit} r {sub(/^          /, ""); print}'
  }
  # pr-light is the ONLY runner of the PR path: no merge-queue label (mq) may sit on it. X64 is allowed (clean-room X64 pool, not the gx10 build host).
  if grep -qE '"mq"|\bmq\b' <<< "$(job pr-light | grep -m1 '^    runs-on:')"; then
    fail=$((fail + 1)); echo "FAIL pr-light: runs-on carries a merge-queue label"; else pass=$((pass + 1)); fi
  # Opus-A on #5964: the sections that run only for a PR (guard-tree incl. R-2 / 11.1, pr-review-sign; pr-review-shadow is LAB, #5996)
  # ran inside x86-main, which a PR no longer runs. pr-light must run both, and the feeder must judge pr-light.
  for sec in guard-tree pr-review-sign; do
    if grep -q -- "--sections '[^']*\b$sec\b" <<<"$(job pr-light)"; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL pr-light: does not run the PR-only section $sec"; fi
  done
  if grep -q '^export GUARD_CHECK_NAME="${GUARD_CHECK_NAME:-pr-light}"' "${BASH_SOURCE[0]%/*}/mq_feeder.sh"; then pass=$((pass + 1)); else
    fail=$((fail + 1)); echo "FAIL mq_feeder: GUARD_CHECK_NAME is not pr-light, so it judges a check a PR no longer runs"; fi
  prlrow() { # prlrow WF NAME JOB WANT(0|red) EVT PRL [extra env...]
    local f="$1" n="$2" j="$3" want="$4" ev="$5" prl="$6" rc scr; shift 6
    scr=$(stepscript "$f" "$j")
    [ -n "$scr" ] || { fail=$((fail + 1)); echo "FAIL prl-$n: no run script found for $j"; return; }
    rc=0
    env EVT="$ev" PRL="$prl" PRF=success DRAFT="" RESULTS="null" MG="skipped" MG_X86="" MG_DET="" MG_CITE="" ADV="skipped" \
      X86="null" DET="null" WT="success" MST="success" SHARD_RESULT="skipped" WT_REUSE="" WT_CITE="" "$@" \
      bash -c "$scr" > /dev/null 2>&1 || rc=$?
    case "$want" in
      0) [ "$rc" = 0 ] ;;
      red) [ "$rc" != 0 ] ;;
    esac && pass=$((pass + 1)) || { fail=$((fail + 1)); echo "FAIL prl-$n: want $want got rc=$rc"; }
  }
  heavy_green() { # heavy_green JOB -> env assignments that make JOB's heavy-job inputs all green
    case "$1" in
      ci-gate) printf '%s\n' 'RESULTS={"sov.gate":{"result":"success"}}' ;;
      gate) printf '%s\n' \
        'X86={"guard-tree":{"result":"success"},"guard-cargo":{"result":"success"},"sov.gate":{"result":"success"}}' \
        'GRD={"guard-tree":{"result":"success"},"guard-cargo":{"result":"success"},"sov.gate":{"result":"success"}}' \
        GRDR=success 'DET={"determinism-compare":{"result":"success"}}' ;;
      workspace-test) printf '%s\n' SHARD_RESULT=success ;;
    esac
  }
  prlsuite() { # prlsuite WF TAG -> every row against workflow WF (TAG names the variant)
    local f="$1" t="$2" j hv
    for j in ci-gate gate workspace-test; do
      mapfile -t hv < <(heavy_green "$j")
      # a pull_request: pr-light green AND heavy green passes; pr-light anything else is RED
      prlrow "$f" "$t-$j-pr-heavy-green-light-ok"   "$j" 0   pull_request success PRF=success "${hv[@]}"
      prlrow "$f" "$t-$j-pr-light-failed"    "$j" red pull_request failure "${hv[@]}"
      prlrow "$f" "$t-$j-pr-light-skipped"   "$j" red pull_request skipped "${hv[@]}"
      prlrow "$f" "$t-$j-pr-light-cancelled" "$j" red pull_request cancelled "${hv[@]}"
      prlrow "$f" "$t-$j-pr-light-empty"     "$j" red pull_request "" "${hv[@]}"
      [ "$j" = workspace-test ] || prlrow "$f" "$t-$j-pr-fast-failed" "$j" red pull_request success PRF=failure "${hv[@]}"
      # the FAIL direction: heavy jobs skipped on EVERY event, a pull_request included, pr-light adversarially green
      [ "$j" = workspace-test ] || prlrow "$f" "$t-$j-pr-heavy-skipped"   "$j" 0 pull_request success
      prlrow "$f" "$t-$j-mg-heavy-skipped"   "$j" red merge_group success
      prlrow "$f" "$t-$j-push-heavy-skipped" "$j" red push success
      prlrow "$f" "$t-$j-empty-heavy-skipped" "$j" red "" success
      prlrow "$f" "$t-$j-unknown-heavy-skipped" "$j" red workflow_dispatch success
      prlrow "$f" "$t-$j-mg-heavy-skipped-light-skipped" "$j" red merge_group skipped
      prlrow "$f" "$t-$j-pr-heavy-skipped-light-skipped" "$j" red pull_request skipped
    done
    # a pull_request whose heavy jobs FAILED is RED even with pr-light green
    prlrow "$f" "$t-ci-gate-pr-x86-failed" ci-gate 0 pull_request success 'RESULTS={"sov.gate":{"result":"failure"}}'
    prlrow "$f" "$t-gate-pr-determinism-failed" gate 0 pull_request success \
      'X86={"guard-tree":{"result":"success"},"guard-cargo":{"result":"success"},"sov.gate":{"result":"success"}}' \
      'DET={"determinism-compare":{"result":"failure"}}'
    prlrow "$f" "$t-gate-pr-determinism-missing" gate 0 pull_request success \
      'X86={"guard-tree":{"result":"success"},"guard-cargo":{"result":"success"},"sov.gate":{"result":"success"}}'
    : # ORDER 222: no PR row for workspace-test (push and nightly only)
    : prlrow "$f" "$t-workspace-test-pr-shards-failed" workspace-test 0 pull_request success SHARD_RESULT=failure
    # controls: the same scripts still pass a merge_group / push whose heavy jobs ran and passed, pr-light not owed there
    prlrow "$f" "$t-ci-gate-mg-heavy-green" ci-gate 0 merge_group skipped \
      MG=skipped ADV=skipped 'RESULTS={"sov.gate":{"result":"success"}}'
    prlrow "$f" "$t-gate-mg-heavy-green" gate 0 merge_group skipped \
      'X86={"guard-tree":{"result":"success"},"guard-cargo":{"result":"success"},"sov.gate":{"result":"success"}}' \
      'GRD={"guard-tree":{"result":"success"},"guard-cargo":{"result":"success"},"sov.gate":{"result":"success"}}' GRDR=success \
      'DET={"determinism-compare":{"result":"success"}}'
    # an empty event is not a pull_request: it never owes pr-light, and never passes on pr-light alone
    for j in ci-gate gate workspace-test; do
      mapfile -t hv < <(heavy_green "$j")
      prlrow "$f" "$t-$j-empty-heavy-green-light-skipped" "$j" 0 "" skipped "${hv[@]}"
    done
    prlrow "$f" "$t-workspace-test-mg-shards-ran" workspace-test red merge_group skipped SHARD_RESULT=skipped
  }
  prlsuite "$wf" real
  prlmut() { # prlmut NAME SED_EXPR: the mutant must change ci.yml and at least one prl row must go RED against it
    sed -E "$2" "$wf" > "$T/prl-mut.yml"
    if cmp -s "$wf" "$T/prl-mut.yml"; then
      fail=$((fail + 1)); echo "FAIL mutant $1: the sed did not change ci.yml"; return; fi
    local before=$fail; local keep=$pass
    prlsuite "$T/prl-mut.yml" "mut-$1" > "$T/prl-mut.out" 2>&1 || true
    # prlsuite counts into pass/fail; undo its counting and judge the mutant by whether it produced a FAIL
    local newfail=$((fail - before)); fail=$before; pass=$keep
    if [ "$newfail" -gt 0 ]; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL mutant $1: no prl row went RED (the event check is not guarded)"; fi
  }
  prlmut event-check-deleted-ci-gate '/^  ci-gate:$/,/^  gate:$/{s/if \[ "\$\{EVT:-\}" = pull_request \]; then/if true; then/}'
  prlmut event-check-deleted-gate '/^  gate:$/,$ {s/if \[ "\$\{EVT:-\}" = pull_request \]; then/if true; then/}'
  prlmut event-check-deleted-workspace-test '/^  workspace-test:$/,/^  ci-gate:$/{s/if \[ "\$\{EVT:-\}" = pull_request \]; then/if true; then/}'
  prlmut empty-event-counts-as-pr '/^  ci-gate:$/,/^  gate:$/{s/if \[ "\$\{EVT:-\}" = pull_request \]; then/if [ "${EVT:-pull_request}" = pull_request ]; then/}'
  prlmut pr-light-result-ignored '/^  ci-gate:$/,/^  gate:$/{s/\[ "\$\{PRL:-\}" = success \] \|\| /true || /}'
  poolrows() { # poolrows WF -> one line per violated pool row
    local j l want
    local plain="runs-on: [self-hosted, Linux, X64, clean-room]"
    # PR-only jobs: tier2 or ci capability on pull_request, clean-room on every other event (the else branch must stay clean-room)
    local expr="runs-on: \${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}"
    local expr_ci="runs-on: \${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"ci\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}"
    for j in x86-main x86-main-advisories workspace-test-shard guards; do
      l=$(awk -v j="  $j:" '$0 == j {f = 1; next} f && /^  [A-Za-z0-9_-]+:$/ {exit} f' "$1" 2> /dev/null | grep -m1 '^    runs-on:' | sed -E 's/^ +//; s/ +#.*$//')
      if [ "$l" != "$plain" ] && [ "$l" != "$expr" ] && [ "$l" != "$expr_ci" ]; then
        echo "$j does not land on the clean-room pool (runs-on: $l)"; fi
    done
  }
  pr=$(poolrows "$wf")
  if [ -z "$pr" ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL wiring: $pr"; fi
  poolmut() { # poolmut NAME EXPECTED_VIOLATION SED_EXPR: the mutant must change ci.yml and poolrows must name the violation
    sed -E "$3" "$wf" > "$T/pool-mut.yml"
    if [ ! -s "$T/pool-mut.yml" ] || cmp -s "$wf" "$T/pool-mut.yml"; then
      fail=$((fail + 1)); echo "FAIL mutant $1: the sed did not change ci.yml (a mutant that cannot fail)"; return; fi
    if grep -qF -- "$2" <<< "$(poolrows "$T/pool-mut.yml")"; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL mutant $1: poolrows did not report '$2'"; fi
  }
  poolmut pool-loses-clean-room "does not land on the clean-room pool" '/^  x86-main:$/,/^    steps:/{s/clean-room/build/}'
  poolmut pool-back-on-pr-only "does not land on the clean-room pool" '/^  x86-main-advisories:$/,/^    steps:/{s/clean-room"\]/clean-room","pr-only"]/}'
  poolmut pool-advisories-takes-mq "does not land on the clean-room pool" '/^  x86-main-advisories:$/,/^    steps:/{s/clean-room"\]/mq"]/}'
  poolmut pool-advisories-event-conditional "does not land on the clean-room pool" '/^  x86-main-advisories:$/,/^    steps:/{s/^    runs-on: .*/    runs-on: ${{ github.event_name == '"'"'merge_group'"'"' \&\& fromJSON('"'"'["clean-room"]'"'"') || fromJSON('"'"'["clean-room"]'"'"') }}/}'
  poolmut mq-lane-uncertified-seat "does not land on the clean-room pool" '/^  x86-main:$/,/^    steps:/{s/clean-room\]/mq]/}'
  poolmut mq-lane-uncertified-seat-shard "does not land on the clean-room pool" '/^  workspace-test-shard:$/,/^    steps:/{s/clean-room"\]/mq"]/}'
  poolmut mq-lane-uncertified-seat-guards "does not land on the clean-room pool" '/^  guards:$/,/^    steps:/{s/clean-room\]/mq]/}'
  poolmut third-label-on-x86-main "does not land on the clean-room pool" '/^  x86-main:$/,/^    steps:/{s/clean-room\]/clean-room, build]/}'
  sed -E '/^  x86-main-advisories:$/,/^    steps:/{s/"tier2"/"ci"/}' "$wf" > "$T/pool-ci-ok.yml"
  if [ -s "$T/pool-ci-ok.yml" ] && ! cmp -s "$wf" "$T/pool-ci-ok.yml" && [ -z "$(poolrows "$T/pool-ci-ok.yml")" ]; then
    pass=$((pass + 1))
  else
    fail=$((fail + 1)); echo "FAIL pool-ci-pr-accepted: poolrows rejected valid expr_ci on x86-main-advisories"
  fi
  poolmut pool-ci-on-merge-group "does not land on the clean-room pool" '/^  x86-main-advisories:$/,/^    steps:/{s/clean-room"\]/ci"]/}'

  # S1 (20X): mg-reuse runs on push only, so on merge_group it is SKIPPED and every dependent
  # runs only because its own `if:` carries !cancelled()/always() (a skipped need otherwise skips
  # the job). Scoped to the job: the `if:` is mg-reuse's own 4-space key, never a string found
  # anywhere in the file; a merge_group in it would let a queue entry reuse. Each check has a
  # mutant that must go RED (the same-string-in-another-job mutant is the unanchored-grep hole).
  mgshape() { # mgshape FILE -> one line per violation
    awk -v tok='(^|[^A-Za-z0-9_-])mg-reuse($|[^A-Za-z0-9_-])' -v want="if: github.event_name == 'push' && github.ref == 'refs/heads/main'" '
      /^  [A-Za-z0-9_-]+:$/ { j = $1; sub(/:$/, "", j); seen[j] = 1; next }
      /^    if:/    { jif[j] = $0; sub(/^    /, "", jif[j]) }
      /^    runs-on:/ { jrun[j] = $0 }
      /^    needs:/ || (inn && /^      /) { jneeds[j] = jneeds[j] $0 }
      /^    needs:/ { inn = 1; if ($0 ~ tok) dep[j] = 1; next }
      inn && /^      / { if ($0 ~ tok) dep[j] = 1; next }
      /^    [A-Za-z]/ { inn = 0 }
      END {
        if (jif["mg-reuse"] != want) print "mg-reuse job-level if is not the push-only key: [" jif["mg-reuse"] "]"
        if (jif["mg-reuse"] ~ /merge_group/) print "mg-reuse if names merge_group: a queue entry could reuse"
        # once the receipt judge exists, the test-ran marker must be keyed on its verdict, else a receipt run reads as tested
        if (("receipt-judge" in seen) && (jneeds["workspace-test-ran"] !~ /receipt-judge/ || jif["workspace-test-ran"] !~ /receipt-judge\.outputs\.ok/)) print "workspace-test-ran ignores receipt-judge: a receipt-reuse run would read as tested"
        # the marker must prove the shards ran: it needs them and its if requires their success (else a run with skipped shards owns it)
        if (jneeds["workspace-test-ran"] !~ /workspace-test-shard/) print "workspace-test-ran does not need workspace-test-shard: the marker no longer proves the shards ran"
        if (jif["workspace-test-ran"] !~ /needs\.workspace-test-shard\.result == .success./) print "workspace-test-ran if lacks the shard success clause: skipped or failed shards would still own the marker"
        # the reuse lookup gates every queue entry shard, so it shares their lane: the plain clean-room seats
        if (jrun["mg-reuse-wt"] !~ /clean-room\]/ || jrun["mg-reuse-wt"] ~ /mq|build|pr-only/) print "mg-reuse-wt is not on the plain clean-room lane: it would queue off the certified seats"
        n = split("x86-main determinism x86-main-advisories ci-gate gate", must, " ")
        for (i = 1; i <= n; i++) {
          if (!(must[i] in seen)) print "job " must[i] " is missing from the workflow"
          else if (!(must[i] in dep)) print "job " must[i] " no longer needs mg-reuse (its position in the chain is unproven)"
        }
        for (k in dep) if (jif[k] !~ /!cancelled\(\)|always\(\)/) print "job " k " needs mg-reuse but its if lacks !cancelled()/always(): skipped with it on merge_group"
      }' "$1" || echo "mgshape: awk failed on $1 (fail closed)"
  }
  local ms; ms=$(mgshape "$wf"); [ -s "$wf" ] || ms="${ms:+$ms; }mgshape: $wf is missing or empty"
  if [ -z "$ms" ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL wiring: $ms"; fi
  mgmut() { # mgmut NAME EXPECTED_VIOLATION SED_EXPR: the mutant must differ from ci.yml and mgshape must name the violation
    sed -E "$3" "$wf" > "$T/mut.yml"
    if [ ! -s "$T/mut.yml" ] || cmp -s "$wf" "$T/mut.yml"; then
      fail=$((fail + 1)); echo "FAIL mutant $1: the sed did not change ci.yml (a mutant that cannot fail)"; return
    fi
    if mgshape "$T/mut.yml" | grep -qF -- "$2"; then pass=$((pass + 1)); else
      fail=$((fail + 1)); echo "FAIL mutant $1: mgshape did not report '$2'"; fi
  }
  if [ -n "$(mgshape /nonexistent/ci.yml 2>/dev/null)" ]; then pass=$((pass + 1)); else
    fail=$((fail + 1)); echo "FAIL mutant mgshape-unreadable: an unreadable workflow passed green (fails open)"; fi
  mgmut mg-if-old-merge_group "mg-reuse if names merge_group" "s/^    if: github.event_name == 'push' && github.ref == 'refs\/heads\/main'/    if: github.event_name == 'merge_group' || (github.event_name == 'push' \&\& github.ref == 'refs\/heads\/main')/"
  mgmut mg-if-removed-string-elsewhere "is not the push-only key" "/^    if: github.event_name == 'push' && github.ref == 'refs\/heads\/main'/{s/.*/    # if: github.event_name == 'push' \&\& github.ref == 'refs\/heads\/main'/}"
  mgmut x86-main-if-loses-cancelled "job x86-main needs mg-reuse but its if lacks" "s/!cancelled\(\) && needs.mg-reuse.outputs.x86 != .1. && \(github.event_name == .push. \|\| github.event_name == .schedule. \|\| \(github.event_name == .workflow_dispatch. && github.ref == .refs\/heads\/main.\)\) && github.event.pull_request.draft != true/needs.mg-reuse.outputs.x86 != '1'/"
  mgmut determinism-if-loses-cancelled "job determinism needs mg-reuse but its if lacks" '/^  determinism:$/,/^    runs-on:/{s/^    if: \$\{\{ !cancelled\(\) && /    if: ${{ /}'
  mgmut x86-main-needs-lookalike "job x86-main no longer needs mg-reuse" '/^  x86-main:$/,/^    if:/{s/^    needs: \[mg-reuse\]$/    needs: [mg-reuse-self-test]/}'
  mgmut x86-main-drops-needs "job x86-main no longer needs mg-reuse" '/^  x86-main:$/,/^    if:/{/^    needs: \[mg-reuse\]$/d}'
  mgmut gate-if-loses-always "job gate needs mg-reuse but its if lacks" "/^  gate:\$/,/^    steps:/{s/^    if: always\(\)/    if: success()/}"
  # once a receipt-judge job exists (#5850), the marker must need it and key its if on the verdict
  mgmut ran-marker-ignores-receipt-judge "workspace-test-ran ignores receipt-judge" 's#^  workspace-test-ran:$#  receipt-judge:\n    runs-on: x\n  workspace-test-ran:#'
  mgmut ran-marker-needs-judge-but-if-ignores-it "workspace-test-ran ignores receipt-judge" 's#^  workspace-test-ran:$#  receipt-judge:\n    runs-on: x\n  workspace-test-ran:\n    needs: [receipt-judge]#'
  mgmut ran-marker-drops-shard-needs "workspace-test-ran does not need workspace-test-shard" '/^  workspace-test-ran:$/,/^    runs-on:/{/^    needs: \[workspace-test-shard\]$/d}'
  mgmut ran-marker-if-drops-shard-result "workspace-test-ran if lacks the shard success clause" "/^  workspace-test-ran:\$/,/^    runs-on:/{s/ \&\& needs.workspace-test-shard.result == 'success'//}"
  mgmut mg-reuse-wt-leaves-clean-room "mg-reuse-wt is not on the plain clean-room lane" '/^  mg-reuse-wt:$/,/^    timeout-minutes:/{s/clean-room\]/mq]/}'

  # #7073: a hand start on main tests like the nightly. Without that part, each of the three pinned rows must be RED. One case.
  local hj hv red=0
  for hj in x86-main:x86_if determinism:det_if workspace-test-shard:shard_if; do
    hv=${hj#*:} hj=${hj%:*}
    sed -E "/^  $hj:\$/,/^    if:/s/ \|\| \(github.event_name == .workflow_dispatch. && github.ref == .refs\/heads\/main.\)//" "$wf" > "$T/hand-mut.yml"
    if ! cmp -s "$wf" "$T/hand-mut.yml" && (wf="$T/hand-mut.yml"; fail=0; wire "$hj" "${!hv}" > /dev/null; [ "$fail" = 1 ]); then
      red=$((red + 1)); else echo "FAIL mutant $hj-loses-hand-start: its wire row stayed green"; fi
  done
  if [ "$red" = 3 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); fi

  # Positive control for wire itself: one job of more than 64 KiB (a pipe buffer) whose
  # wanted line comes first. A pipe from job into grep -q takes SIGPIPE on this every
  # time, so if wire ever pipes again this row FAILs deterministically.
  local wf_real="$wf"
  wf="$T/wire-big.yml"
  { printf 'jobs:\n  wire-big:\n    needs: [mg-reuse]\n    steps:\n'
    awk 'BEGIN { for (i = 0; i < 3000; i++) printf "      - run: echo wire-control-filler-%05d\n", i }'
    printf '  after-big:\n    needs: [wire-big]\n'
  } > "$wf"
  wire wire-big 'needs: [mg-reuse]'
  wf="$wf_real"

  rm -rf "${T:?}"
  echo "ci_mg_reuse self-test: $pass passed, $fail failed"
  [ "$fail" -eq 0 ] && [ "$pass" -gt 0 ]
}

case "${1-}" in
  decide) shift; decide "$@" ;;
  resolve) shift; resolve "$@" ;;
  decide-push) shift; decide_push "$@" ;;
  resolve-push) shift; resolve_push "$@" ;;
  --self-test) shift; self_test "$@" ;;
  *) usage ;;
esac
