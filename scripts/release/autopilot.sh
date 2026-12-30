#!/usr/bin/env bash
# Release autopilot (PMAT-1098; APR-RELEASE-001 §4 T-0..T-4, rev 2026-09-16), first run for 0.68.2
# (EPIC #3477). Fail-closed: every irreversible step sits behind the repo's own gate. Terminal states
# only in STATUS, full logs beside it. Never --force, never --allow-dirty, never a skip.
# The train's identity is DERIVED (#3618, scripts/release/lib_release_params.sh): the version is the
# one argument; milestone, epic and the state dir AP are read from GitHub and the repo, never literals.
#
#   autopilot.sh <version> <bump-pr> [from-step] [to-step]
#   steps: wait dogfood models readiness tag cleanroom assets preflight publish dryrun cascade install hosts postpub ledger close
#   The publish dry run (rc_publish_gate.sh --verify) runs in `tag`, ahead of the tag; `dryrun` reads its receipt.
#   T-4 for THIS train (operator 2026-09-17): cascade DRY-RUN receipt, then STOP and report — the cascade
#   itself is the operator's step. Default to-step is dryrun; `cascade` and later run only when named.
#   T-3 dispatches paiml/infra clean-room.yml with -f ref=<tag> (infra#621) and records the run id;
#   cascade-publish.sh refuses without a green `clean-room (aprender)` on exactly the tag commit.
#   (§4.1 freeze and §4.2 bump are prepare_bump.sh: they need review, so they are not in here)
set -uo pipefail
# D2/D3: $0-derived root, resolved BEFORE any cd and before the params that need it.
# NOT `git rev-parse --show-toplevel` -- git refuses a container bind-mounted tree (#3586).
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)" || { echo "cannot resolve the repo root from $0" >&2; exit 2; }
# THE HOSTS THIS TRAIN VISITS, declared ONCE and walked by the hosts step below (#3732). The dogfood
# matrix is derived from what the train reaches, so `autopilot.sh --visited` prints exactly these,
# from these variables, and scripts/check_dogfood_matrix_is_visited.sh judges the gate's matrix
# against them: a host visited but not demanded, or demanded but not visited, is RED.
ASSET_HOSTS="gx10 aarch64-unknown-linux-gnu|yoga x86_64-unknown-linux-gnu"   # the CUDA release asset runs here
INSTALLER_HOSTS="intel --cpu|gx10 --cpu"                                        # install.sh at the tag runs here
TRAIN_HOST="${RELEASE_TRAIN_HOST:-lambda}"  # the host this train runs on (APR-RELEASE-001; ledger.py: host_class lambda)
matrix_hosts() { sed -n 's/^HOSTS="\(.*\)"$/\1/p' "$REPO_ROOT/scripts/check_multiplatform_dogfood.sh" | head -n 1; }
if [ "${1:-}" = "--visited" ]; then
  # no gh, no network, nothing run: one line per (host, how) the hosts step would reach
  printf '%s\n' "$ASSET_HOSTS" | tr '|' '\n' | while read -r h _; do printf 'VISITED %s release-asset\n' "$h"; done
  printf '%s\n' "$INSTALLER_HOSTS" | tr '|' '\n' | while read -r h _; do printf 'VISITED %s installer\n' "$h"; done
  mh=$(matrix_hosts); [ -n "$mh" ] || { echo "autopilot --visited: cannot read HOSTS from scripts/check_multiplatform_dogfood.sh" >&2; exit 2; }
  for h in $mh; do
    if [ "$h" = "$TRAIN_HOST" ]; then printf 'VISITED %s host-receipt-local\n' "$h"; else printf 'VISITED %s host-receipt-ssh\n' "$h"; fi
  done
  exit 0
fi
# shellcheck source=scripts/release/lib_release_params.sh
. "$REPO_ROOT/scripts/release/lib_release_params.sh" || exit 2
release_params "${1:-}" "$REPO_ROOT" || { echo "usage: autopilot.sh <version> <bump-pr> [from-step] [to-step]" >&2; exit 2; }
# REHEARSAL (APR-071 B1, H10): scripts/release/rehearse.sh runs these same steps every night with
# RELEASE_REHEARSAL=1, inside its own state dir. Each write this script makes on release day becomes a
# `WOULD` line there, and each step that dispatches a producer on the tag reads that night's producer
# on main's head instead (lib_rehearsal.sh). With RELEASE_REHEARSAL unset not one line below changes.
rehearsal() { [ "${RELEASE_REHEARSAL:-}" = 1 ]; }
if rehearsal; then
  # shellcheck source=scripts/release/lib_rehearsal.sh
  . "$REPO_ROOT/scripts/release/lib_rehearsal.sh" || exit 2
fi
STATUS="$AP/STATUS"; LOG="$AP/autopilot.log"
# #4950 G2: GitHub polls share one fleet-wide hourly budget, so one object is polled at most every 300 s.
# AP_SETTLE is the one short wait, between a dispatch and the first look for the run it created.
AP_POLL=300; AP_SETTLE=30
PR="${2:?usage: autopilot.sh <version> <bump-pr> [from-step] [to-step]}"; FROM="${3:-wait}"; TO="${4:-dryrun}"
STEPS=(wait dogfood models readiness tag cleanroom assets preflight publish dryrun cascade install hosts postpub ledger close)
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$STATUS" >> "$LOG"; }
die() { say "STOP $*"; exit 1; }
run_step() { # run_step <name>: true when <name> is at or after FROM and at or before TO
    local s seen=0 past=0
    for s in "${STEPS[@]}"; do
        [ "$s" = "$FROM" ] && seen=1
        [ "$s" = "$1" ] && { [ $seen = 1 ] && [ $past = 0 ]; return; }
        [ "$s" = "$TO" ] && past=1
    done
    return 1
}
# ap_policy_applies <version> -> prints 1 when the STANDING RELEASE POLICY (`ladder.release_policy` in the
# release commit's contracts/model-capability-ladder-v1.yaml, read by its own scripts/lib/release_policy.sh)
# covers <version>, else 0. Run from the release worktree. Non-zero (reason on stderr) when it cannot be
# judged, or when a per-release emergency scope also names a covered version: never "no policy".
# Under the policy the release ships on CRUX smoke on lambda and gx10 (the models lane, crux mode);
# release-readiness is not run, and the larger ladder rows are the nightly's, ticketed on red.
ap_policy_applies() {
    ( . scripts/lib/release_policy.sh || exit 2
      t=$(mktemp) || exit 2
      release_policy_ladder contracts/model-capability-ladder-v1.yaml "$1" > "$t"; r=$?
      l=$(cat "$t"); rm -f "${t:?}"
      [ -z "$l" ] || [ "$l" = contracts/model-capability-ladder-v1.yaml ] || rm -f "${l:?}"
      [ "$r" = 0 ] || { printf '%s\n' "$RP_WHY" >&2; exit "$r"; }
      printf '%s\n' "$RP_APPLIES" )
}
# ap_rp_known_failures: the release commit's own policy library, sourced in a subshell (as
# ap_policy_applies does), prints the known-failures section. It lists; it checks nothing.
ap_rp_known_failures() {
    ( . scripts/lib/release_policy.sh || exit 2
      rp_known_failures contracts/model-capability-ladder-v1.yaml "$REPO" )
}
# ap_known_failures NOTES: under the standing release policy the release notes list every known failure
# with its ticket (ladder.known_red, then the models nightly's open red-row issues), appended once. It
# lists; it never stops the release. rc 2 only when the release commit's ladder cannot be read.
ap_known_failures() {
    grep -qF '## Known failures' -- "$1" && return 0
    ap_rp_known_failures > "$1.kf" || return 2
    { printf '\n'; cat -- "$1.kf"; } >> "$1" || return 2
    rm -f -- "${1:?}.kf"
}
# D1: pure-bash membership. `producer | grep -q` returns 141 on SIGPIPE under pipefail,
# so the old form could fail step-name validation for a reason unrelated to the step name.
case " ${STEPS[*]} " in *" $FROM "*) ;; *) die "unknown step '$FROM' (${STEPS[*]})" ;; esac
case " ${STEPS[*]} " in *" $TO "*) ;; *) die "unknown to-step '$TO' (${STEPS[*]})" ;; esac
# the milestone and epic, derived once, before any step can need them (#3618)
MS=$(release_milestone_number) || die "milestone $V: cannot resolve exactly one"
EPIC=$(release_epic_number) || die "release epic for $V: cannot resolve exactly one"
say "PARAMS V=$V T=$T milestone=#$MS epic=#$EPIC AP=$AP"
CARGO_BIN="${CARGO_HOME:-$HOME/.cargo}/bin"
export PATH="$CARGO_BIN:$PATH"
unset CARGO_REGISTRY_TOKEN
WT="$AP/wt"
say "START autopilot pid=$$ pr=#$PR from=$FROM to=$TO"
# #4929, the runner-wait rule (C354 3b-3f, C357 1): it reads and prints, inside the waits below; its rc never
# stops the pass and it gates no publish. A pass job waiting >10 min for a runner prints a HOLD line (a3 arms
# nothing, no PR push), lifted when the job starts or after 60 min; every exit prints the PASS-REPORT line.
PRW="$REPO_ROOT/scripts/release/pass_runner_wait.sh"
bash "$PRW" start "$AP" >> "$LOG" 2>&1 || say "RUNNER-WAIT no pass start recorded in $AP: the rule cannot judge this pass"
rw_read() { # rw_read <repo> <run>: the wait's one read of the run's jobs, judged by the rule (prints only)
  local l
  mkdir -p -- "$AP/runner-jobs" && bash "$PRW" jobs "$1" "$2" "$AP/runner-jobs/$2.json" 2>> "$LOG" || return 1
  while IFS= read -r l; do say "$l"; done < <(bash "$PRW" tick "$AP" "$AP/runner-jobs/$2.json")
}
rw_end() { # the end-of-pass print: merges to main since the pass start, runner wait p50/p90, trigger count
  local s m
  s=$(cat -- "$AP/pass-start" 2> /dev/null) || return 0
  git -C "$REPO_ROOT" fetch -q origin main >> "$LOG" 2>&1 || :
  m=$(git -C "$REPO_ROOT" rev-list --count --first-parent --since="@$s" origin/main 2>> "$LOG") || m=unknown
  say "$(bash "$PRW" report "$AP" "$m")"
}
trap rw_end EXIT

# #7073: the tag step needs a green full run of exactly the release commit, and one can be STARTED only while that
# commit is the head of main. So it is asked here, hours before the tag step, and started when it still can be.
full_run_early() { # full_run_early <release commit>
    local o rc=0 i way
    way="autopilot.sh $V <number of that commit's merged request: gh api repos/$REPO/commits/COMMIT/pulls>. The tag needs a green push run there too (SHA_CHECKS_EVENT=push bash scripts/release/sha_checks.sh COMMIT CI:workspace-test; a cancelled one: gh run rerun <id>). What merged after $1 then ships too."
    o=$(bash "$REPO_ROOT/scripts/release/sha_checks.sh" --full "$1" 2>&1) || rc=$?
    say "FULL-RUN $o"
    case "$rc:$o" in 0:*|3:*"still running"*|3:*"being re-run"*) return ;; 3:*) ;; *) die "$o" ;; esac
    if [ "$(git rev-parse origin/main)" = "$1" ]; then
        gh workflow run ci.yml --repo "$REPO" --ref main >> "$LOG" 2>&1 || die "the start of a full run of $1 failed; start it now: gh workflow run ci.yml --repo $REPO --ref main"
        sleep "$AP_SETTLE"
        for i in 1 2 3; do
            rc=0; o=$(bash "$REPO_ROOT/scripts/release/sha_checks.sh" --full "$1" 2>&1) || rc=$?
            case "$rc:$o" in 0:*|3:*"still running"*) say "FULL-RUN started on $1: $o"; return ;; 1:*|4:*) die "a full run of $1 was started; $o" ;; esac
            [ "$i" = 3 ] || sleep "$AP_POLL"
        done
        die "a full run was started and none is listed for $1 after three looks. Look: gh run list --repo $REPO --workflow ci.yml --branch main --event workflow_dispatch --limit 3 --json databaseId,headSha,status. One on $1: run this command again. Only a newer commit: main got ahead of the start, go on with that one: $way"
    fi
    die "no full run of $1 and none can be started: main has moved past it, so it cannot be tagged. Way out: gh workflow run ci.yml --repo $REPO --ref main; read that run's commit (gh run list --repo $REPO --workflow ci.yml --branch main --event workflow_dispatch --limit 1 --json headSha; see that the run is the new one); then $way"
}

# 1. wait: the bump PR merges; its merge commit is the release commit
if run_step wait && rehearsal; then
  die "rehearsal: no bump PR to wait for -- the bump commit is local (start at dogfood)"
fi
if run_step wait; then
  while :; do
    s=$(gh pr view "$PR" --repo $REPO --json state -q .state) || s=unknown
    [ "$s" = MERGED ] && break; [ "$s" = CLOSED ] && die "#$PR closed unmerged"
    sleep "$AP_POLL"
  done
fi
if rehearsal; then
  # the bump commit prepare_bump.sh --ship made in the rehearsal's clone; rehearse.sh moved the
  # state-dir origin's main to it (inside the state dir, H10), so the checks below read it as merged
  MC=${RELEASE_REHEARSAL_MC:-}
  [ -n "$MC" ] || die "rehearsal: RELEASE_REHEARSAL_MC is unset (the ship stage made no bump commit)"
  say "RELEASE COMMIT $MC (rehearsal: the local bump commit, never pushed)"
else
  MC=$(gh pr view "$PR" --repo $REPO --json mergeCommit -q .mergeCommit.oid)
  [ -n "$MC" ] || die "#$PR has no merge commit"
  say "RELEASE COMMIT $MC (#$PR)"
fi
cd "$REPO_ROOT" || die "no repo"
git fetch -q origin main >> "$LOG" 2>&1 || die "fetch failed"
git merge-base --is-ancestor "$MC" origin/main || die "merge commit $MC not on origin/main"
rehearsal || git rev-parse -q --verify "refs/tags/$T" > /dev/null || full_run_early "$MC"
if rehearsal; then
  _rc=${RELEASE_REHEARSAL_C:-}
  _cv=$([ -n "$_rc" ] && git show "$_rc:Cargo.toml" 2>/dev/null \
    | sed -n '/^\[workspace\.package\]/,/^\[/s/^version *= *"\([^"]*\)".*/\1/p' | head -1)
  if [ -n "$_rc" ] && [ "$MC" = "$_rc" ] && [ "$_cv" = "$V" ]; then
    say "rehearsal: main at $MC already carries version $V (bumped main)"
  else
    [ -n "$_rc" ] && [ "$(git rev-parse -q --verify "$MC^" 2>/dev/null)" = "$_rc" ] \
      || die "rehearsal: the bump commit $MC is not one commit on C ${_rc:-unset}: the night's producers measured another tree"
  fi
fi
if [ ! -d "$WT" ] || [ "$(git -C "$WT" rev-parse HEAD 2>/dev/null)" != "$MC" ]; then
  [ -d "$WT" ] && git worktree remove --force "$WT" >> "$LOG" 2>&1
  git worktree add --detach "$WT" "$MC" >> "$LOG" 2>&1 || die "worktree add failed"
fi
cd "$WT" || die "cd $WT"
v=$(cargo metadata --no-deps --format-version 1 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["packages"][0]["version"])')
[ "$v" = "$V" ] || die "release commit carries version $v, not $V"
export CARGO_TARGET_DIR="$REPO_ROOT/target"
# The standing release policy, judged ONCE from the release commit: it picks the models lane mode and
# whether readiness runs. cut_tag re-judges it itself (a log is not the gate).
AP_POLICY=$(ap_policy_applies "$V" 2>> "$LOG") || die "the standing release policy cannot be judged for $V (see $LOG): nothing is measured"
# #5174: under the policy the pre-publish dogfood is not run, so no receipt this run prints may claim a dogfood GO
# (check_release_t1_lanes_joined.sh refuses any line that prints one without this swap).
AP_DF_RECEIPT="dogfood GO"; AP_DF_CLOSE="pre-publish dogfood GO at \`$MC\`"; [ "$AP_POLICY" != 1 ] || { AP_DF_RECEIPT="dogfood not run (policy)"; AP_DF_CLOSE="pre-publish dogfood not run (standing release policy)"; }
[ "$AP_POLICY" != 1 ] || say "POLICY: the standing release policy covers $V -- CRUX smoke on lambda and gx10 is the release gate, the pre-publish dogfood (R5) and readiness (R8) are not run, the larger ladder rows are nightly"

# #4950: the cascade publishes to crates.io, which cannot be undone, so it re-proves its own premise
# instead of trusting the cleanroom step's files: the tag on origin is MC, the clean-room (aprender) job
# of the recorded run concluded success, and every tested-sha that run printed is MC. The run id and the
# sha go to $AP/cascade-cleanroom.json, which the ledger step folds into the ledger record.
cascade_cleanroom_at_tag() {
    local crun tc jc jid shas
    [ -s "$AP/cleanroom-run-id" ] || die "no clean-room run recorded for $T -- the cleanroom step has not passed; nothing published"
    crun=$(cat "$AP/cleanroom-run-id")
    tc=$(git ls-remote origin "refs/tags/$T^{}" 2>> "$LOG" | cut -f1) || die "cannot read $T on origin; nothing published"
    [ "$tc" = "$MC" ] || die "$T on origin is at '${tc:-absent}', not the release commit $MC; nothing published"
    jc=$(gh run view "$crun" --repo "$INFRA" --json jobs --jq '.jobs[] | select(.name=="clean-room (aprender)") | select(.status=="completed") | "\(.conclusion) \(.databaseId)"' | head -1)
    jid=${jc#* }; jc=${jc%% *}
    [ "$jc" = success ] || die "clean-room (aprender) run $crun concluded '${jc:-absent}'; nothing published"
    # the job's own log: a whole-run log is unavailable while any sibling job is still running
    shas=$(gh run view --job "$jid" --repo "$INFRA" --log 2>> "$LOG" | grep -oE 'tested-sha: [0-9a-f]{40}' | sort -u)
    [ "$shas" = "tested-sha: $MC" ] || die "clean-room run $crun tested '${shas//$'\n'/ }', not exactly $MC; nothing published"
    jq -n --arg run "$crun" --arg sha "$MC" --arg tag "$T" '{cleanroom_run: $run, tag: $tag, sha: $sha}' > "$AP/cascade-cleanroom.json" \
        || die "cannot write $AP/cascade-cleanroom.json; nothing published"
    say "CASCADE premise: $T is $MC on origin; clean-room run $crun green and tested exactly $MC"
}

# #4950: no unattended publish until the no-secrets check is on the stop list and green. Judged from the
# release commit's own list (contracts/release-ready-v1.yaml, publish stage, the entry whose `seven:` is
# no-secret-in-crates) and run here, on MC, so "green" means green on what is about to be published. A list,
# reader, entry or checker that is missing stops the cascade: absent is never green.
cascade_no_secret_green() {
    local chk
    bash scripts/release/release_ready.sh --budget >> "$LOG" 2>&1 \
        || die "release_ready.sh --budget is not clean at $MC (a stage over its cap, or a carried check missing); nothing published"
    chk=$( . scripts/lib/release_policy.sh || exit 2
        type rp_entries > /dev/null 2>&1 || exit 2
        rp_entries contracts/release-ready-v1.yaml publish || exit 2
        for id in $RP_IDS; do
            awk -v id="$id" 'index($0, "{id: " id ",") && /seven: no-secret-in-crates[,}]/ {
                if (match($0, /checker: "scripts\/[A-Za-z0-9_\/.-]+\.sh/)) print substr($0, RSTART + 10, RLENGTH - 10) }' contracts/release-ready-v1.yaml
        done | head -1 ) || die "the publish entries of contracts/release-ready-v1.yaml cannot be read at $MC; nothing published"
    [ -n "$chk" ] || die "no publish entry carries no-secret-in-crates at $MC; no unattended publish"
    [ -f "$chk" ] || die "the no-secret-in-crates checker $chk does not exist at $MC; nothing published"
    bash "$chk" >> "$LOG" 2>&1 || die "the no-secret-in-crates check $chk is red at $MC; nothing published"
    say "CASCADE no-secret-in-crates: on the publish list and green at $MC ($chk)"
}

# T-1 LANES (C316 item 2d): dogfood and models are two independent measurements of the same
# commit, so they start together and join before readiness. Each is a function below, run as its own
# background job; the join is after the models function. The step bodies are unchanged.
#   TARGET DIRS. Both build `release/apr`, each with different features (dogfood: $FEATS;
#   models: --features cuda). In series the last writer was models, and
#   readiness reads that binary from $CARGO_TARGET_DIR. In parallel one shared dir would be a race over
#   which apr each lane measures, so dogfood builds into its own dir under it and models
#   keeps $CARGO_TARGET_DIR: readiness still reads the apr models built, exactly as before.


# 2. dogfood: the R5 receipt, pre-publish, FULL, on THIS commit -- never inherited (#3708)
#    The T-2 inheritance (operator 2026-09-17) was withdrawn by the cop's ruling on #3708 (2026-09-21).
#    It copied the PARENT's preflight GO forward when the bump diff was version-surface only, but the
#    parent's receipt is at the OLD version, so version-keyed rows (check_model_ladder) were never
#    measured at the release version, and R5 at T-4 refused it anyway: v0.69.0 stopped at the publish
#    preflight 43 min after tagging and ran the real dogfood then, with the tag already public.
#    Now the real dogfood runs here and writes the receipt in this worktree. R5 is judged once, at T-4
#    (check_publish_preflight.sh R5); the T-1 --receipt-only repeat was a duplicate
#    stop and left the release path (#4688).
#    Under the standing release policy this lane is not started and R5 is not run (#5174): it never went
#    green on a release, so it is the nightly's dogfood lane, ticketed on red, until ruled back in.
t1_dogfood() {
  export CARGO_TARGET_DIR="$REPO_ROOT/target/t1-dogfood"
  bash scripts/dogfood.sh --phase pre-publish > "$AP/dogfood-pre-publish.log" 2>&1; rc=$?
  grep -E 'VERDICT' "$AP/dogfood-pre-publish.log" >> "$STATUS"
  [ $rc -eq 0 ] || die "dogfood pre-publish NO-GO rc=$rc ($AP/dogfood-pre-publish.log)"
  [ -z "$(git status --porcelain)" ] || die "tree dirty after dogfood: $(git status --porcelain | head -3 | tr '\n' ' ')"
  say "DOGFOOD GO at $MC (R5 is judged at T-4)"
}


# 2b. models (#3717, #3712 done_when 3): the model matrix, measured AT THIS COMMIT on BOTH hosts
#     before any tag -- lambda here, gx10 over the operator-authorized lambda->gx10 SSH, each with an
#     apr built from $MC and proved to be it. One red cell, an unreachable host, a failed build, a
#     missing receipt or a judge decline is a STOP here, with no tag cut. The same judge re-reads the
#     receipts committed in the bump at T-4 (check_publish_preflight.sh R7); under the standing release
#     policy R7 reads the CRUX receipts this step writes to $AP/models-t1 instead (the preflight step).
t1_models() {
  local measure=ladder; [ "$AP_POLICY" != 1 ] || measure=crux
  if rehearsal; then t1_models_rehearsal "$measure"; return; fi
  MODELS_T1_MEASURE=$measure bash scripts/release/models_t1.sh "$V" "$MC" "$AP/models-t1" > "$AP/models-t1.log" 2>&1; rc=$?
  grep -E '^MODELS ' "$AP/models-t1.log" >> "$STATUS"
  [ $rc -eq 0 ] || die "T-1 model matrix NO-GO rc=$rc: nothing is tagged ($AP/models-t1.log)"
  say "MODELS GO at $MC on lambda and gx10 (measured: $measure)"
}
# Rehearsal: no SSH leg (a remote host is outside the state dir, H10). The night's models-nightly run
# on C is the measurement; its verified bundle (artifact models-t1: the receipts and models_t1.sh's own
# log) is read into $AP/models-t1, where release day's step writes, and its own MODELS line is the
# verdict. It stands in for release day only when it measured in release day's mode.
t1_models_rehearsal() {
  local measure=$1 crun line sha9=${RELEASE_REHEARSAL_C:0:9} art=models-t1
  # #5147: the models job relays crux and uploads it as models-crux; the LAB ladder job of the same run uploads models-t1
  [ "$measure" = ladder ] || art=models-crux
  crun=$(rehearsal_lane models) || die "REHEARSAL lane models on C: $crun"
  rm -rf -- "${AP:?}/models-t1"
  gh run download "$crun" --repo "$REPO" -n "$art" -D "$AP/models-t1" >> "$LOG" 2>&1 \
    || die "REHEARSAL models-nightly run $crun on C has no readable $art artifact"
  cp -- "$AP/models-t1/models-t1.log" "$AP/models-t1.log" \
    || die "REHEARSAL models-nightly run $crun: its bundle holds no models-t1.log"
  grep -E '^MODELS ' "$AP/models-t1.log" >> "$STATUS"
  line=$(grep -E "^MODELS GO .* at $sha9:" "$AP/models-t1.log" | tail -n 1)
  [ -n "$line" ] || die "REHEARSAL models-nightly run $crun printed no MODELS GO at C $sha9 ($AP/models-t1.log)"
  case $measure:$line in
    crux:"MODELS GO (CRUX smoke) "*|ladder:"MODELS GO on "*) ;;
    *) die "REHEARSAL models-nightly run $crun measured another mode than release day's $measure: $line" ;;
  esac
  say "MODELS GO at C $sha9 on lambda and gx10 (measured: $measure; rehearsal: models-nightly run $crun on C, the bump's parent)"
}

# The join. Every selected lane starts now, each in its own process group (set -m), so a lane can be
# stopped with everything it started. A red in any lane stops the pass (item 4): nothing after this
# point runs. Each lane gets one row in $AP/t1-steps.tsv (step, start, end, seconds, verdict;
# start and end are seconds after the launch, which STATUS stamps) and one STEP line in STATUS,
# with its own log as before. GO = the lane exited 0; RED = it exited non-zero
# by itself; STOPPED = it died of the TERM sent because another lane was red; a lane that failed
# by itself in the same second is still RED.
#   WHICH LANES A RED STOPS. dogfood runs only here, so the first red stops it. models is
#   never stopped: its remote leg is an ssh with no pty, so killing the local ssh would leave the remote
#   build and ladder running in the release dir the next pass reuses. models runs to its own verdict.
#   An INT or TERM to the autopilot stops every lane (the lanes no longer share its process group),
#   models included: the operator chose to stop, and the remote leg may run on to its own end.
#   Under the standing release policy dogfood is not a lane at all (#5174; it replaced the D2 hold of
#   #4930): models runs alone, and a dogfood selection prints one NOT-RUN line.
# scripts/check_release_t1_lanes_joined.sh runs this block against stub lanes, and its mutants.
# Under the standing release policy the dogfood lane is not started (#5174); release_ready.sh reads the
# `[ "$s:$AP_POLICY" != <lane>:1 ]` form as that lane being off the release path.
T1_LANES=(); for s in dogfood models; do run_step "$s" && [ "$s:$AP_POLICY" != dogfood:1 ] && T1_LANES+=("$s"); done
[ "$AP_POLICY" != 1 ] || ! run_step dogfood || say "STEP dogfood NOT-RUN: the standing release policy covers this release, so the pre-publish dogfood is not a release gate (R5 is not run at T-4); it is a nightly lane"
if [ "${#T1_LANES[@]}" -gt 0 ]; then
  declare -A T1_STEP=() T1_T0=() T1_STOPPED=()
  trap 'for p in "${!T1_STEP[@]}"; do kill -TERM -- "-$p" 2> /dev/null; done; die "T-1 lanes interrupted"' INT TERM
  t1_launch=$SECONDS; set -m
  for s in "${T1_LANES[@]}"; do "t1_$s" & T1_STEP[$!]=$s; T1_T0[$s]=$SECONDS; done
  set +m
  say "T-1 LANES started together: ${T1_LANES[*]}"
  [ -f "$AP/t1-steps.tsv" ] || printf 'step\tstart\tend\tseconds\tverdict\n' > "$AP/t1-steps.tsv"
  t1_red=''; t1_term_rc=$((128 + $(kill -l TERM)))
  while [ "${#T1_STEP[@]}" -gt 0 ]; do
    t1_pid=''; wait -n -p t1_pid "${!T1_STEP[@]}"; rc=$?
    [ -n "$t1_pid" ] || die "T-1 join: wait returned no lane (rc=$rc) with ${#T1_STEP[@]} still recorded"
    s=${T1_STEP[$t1_pid]}; unset "T1_STEP[$t1_pid]"; t1=$SECONDS
    if [ "$rc" -eq 0 ]; then v=GO; elif [ -n "${T1_STOPPED[$s]:-}" ] && [ "$rc" -eq "$t1_term_rc" ]; then v=STOPPED; else v=RED; t1_red="${t1_red:+$t1_red }$s"; fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$s" "$((T1_T0[$s] - t1_launch))" "$((t1 - t1_launch))" \
      "$((t1 - T1_T0[$s]))" "$v" >> "$AP/t1-steps.tsv"
    say "STEP $s $v rc=$rc seconds=$((t1 - T1_T0[$s]))"
    if [ "$v" = RED ]; then
      for p in "${!T1_STEP[@]}"; do
        [ "${T1_STEP[$p]}" = models ] && continue
        T1_STOPPED[${T1_STEP[$p]}]=1; kill -TERM -- "-$p" 2> /dev/null
      done
    fi
  done
  trap - INT TERM
  [ -z "$t1_red" ] || die "T-1 lane(s) $t1_red RED: dogfood was stopped, models ran to its verdict, nothing is tagged ($AP/t1-steps.tsv)"
  say "T-1 LANES joined GO: ${T1_LANES[*]}"
fi
# 2c. readiness (#3715 done_when 4): the same receipts, graded by pv's release-readiness-v1 SHACL shape,
#     with the dogfood receipt R5 just judged. The T-4 preflight (R8) asks the same wrapper about the
#     committed receipts. Its committed mode is `enforce` (#3715 B1): a Fail verdict, a decline, a caller
#     error or a missing pv each stops here, before any tag exists.
#     Its own step, so a models-only rerun never re-grades.
! run_step readiness || [ "$AP_POLICY" != 1 ] || say "READINESS not run: the standing release policy covers $V (R8 is not run; CRUX smoke at T-1 is the gate)"
if run_step readiness && [ "$AP_POLICY" != 1 ]; then
  DR=$(find .dogfood -maxdepth 1 -name 'receipt-*.json' -type f 2>/dev/null | LC_ALL=C sort | tail -n 1)
  [ -n "$DR" ] || die "T-1 readiness: no dogfood receipt in $WT/.dogfood to grade"
  # #3745: the cells are derived from the candidate's own surface, taken from the apr models_t1 built from
  # $MC (re-proved here: a stale binary's surface would derive another release's cells).
  TD=${CARGO_TARGET_DIR:-$(cargo metadata --no-deps --format-version 1 | jq -r .target_directory)}
  apr_ver=$("$TD/release/apr" --version 2>/dev/null | head -n 1)
  grep -qF "(${MC:0:9}" <<< "$apr_ver" \
    || die "T-1 readiness: $TD/release/apr is not built from $MC -- its surface cannot derive this release's cells"
  "$TD/release/apr" surface --json > "$AP/surface-t1.json" 2>> "$LOG" || die "T-1 readiness: apr surface --json failed"
  bash scripts/release/release_readiness.sh --root "$WT" --version "$V" --commit "$MC" --receipts "$AP/models-t1" \
    --dogfood-receipt "$DR" --surface "$AP/surface-t1.json" --out "$AP/readiness-t1.json" > "$AP/readiness-t1.log" 2>&1; rc=$?
  grep -E '^(ok|WARN|FAIL) +R8 ' "$AP/readiness-t1.log" >> "$STATUS"
  [ $rc -eq 0 ] || die "T-1 release-readiness-v1 rc=$rc: nothing is tagged ($AP/readiness-t1.log)"
  # R10 (operator 2026-09-28): report-only is not an option. A wrapper that prints a WARN R8 row and
  # exits 0 (a hand-edited or stale copy) is a waiver, and a waiver is a stop.
  ! grep -qE '^WARN +R8 ' "$AP/readiness-t1.log" \
    || die "T-1 release-readiness-v1 printed a WARN R8 row (report-only = waiver = stop): nothing is tagged ($AP/readiness-t1.log)"
  say "READINESS ok at $MC"
fi
# 3. tag + a DRAFT release, and the asset build dispatched on the tag (#4690). The release is not
#    public until the `publish` step: binary-release.yml used to fire on `release: published`, so the
#    assets could only be built by publishing first, and a public release stood with no assets, no
#    clean-room and no preflight behind it. Now the build is dispatched (workflow_dispatch, input tag,
#    from the TAG's workflow file) and uploads to the draft; every upload step finds the release by
#    listing, which returns drafts. Publishing later fires `release: published` once more, and that
#    run finds every asset present and rebuilds nothing (#4286).
# cut_tag <version> <tag> <commit>: the release-policy or readiness gate, then `git tag`. The milestone
# cut (PMAT-3459) and the coverage receipt (#4691) left the release path under #4688.
# scripts/check_tag_step_gated.sh runs this function against stubs.
cut_tag() {
    local v=$1 t=$2 mc=$3 pol need
    # The STANDING RELEASE POLICY, re-judged here from the release worktree (never from AP_POLICY or a log).
    # Covered: release-readiness is not run, and the gate is the models lane's CRUX-smoke GO for exactly
    # this commit on both hosts. Unjudgeable -> no tag.
    pol=$(ap_policy_applies "$v") || die "the standing release policy cannot be judged for $v -- no tag"
    # rehearsal: the models GO is the night's producer's, on C, the bump's parent (t1_models_rehearsal)
    local gc=$mc
    if rehearsal; then gc=${RELEASE_REHEARSAL_C:-}; fi
    if [ "$pol" = 1 ]; then
        need="MODELS GO (CRUX smoke) on lambda and gx10 at ${gc:0:9}:"
        grep -qF -- "$need" "${AP:-/nonexistent}/models-t1.log" 2>/dev/null \
            || die "the standing release policy covers $v but ${AP:-<unset AP>}/models-t1.log has no CRUX-smoke GO at ${gc:0:9} -- no tag"
        say "POLICY-GATE $(grep -F -- "$need" "$AP/models-t1.log" | tail -n 1) (readiness not run: the standing release policy covers $v)"
    else
    # #3715 B1 (operator 2026-09-28: "missing or skipped step -> release refused"). FIRST, ahead of the
    # carry and of `git tag`: the readiness step's log must hold an ENFORCED Pass for exactly this version
    # and commit. A run started past `readiness`, a report-mode Pass, a Fail, or no log -> no tag.
    need="ok    R8 #3715 ENFORCE PASS version=$v commit=$mc pv="
    awk -v n="$need" 'index($0, n) == 1 { f = 1 } END { exit !f }' "${AP:-/nonexistent}/readiness-t1.log" 2>/dev/null \
        || die "no '#3715 ENFORCE PASS' for $v at $mc in ${AP:-<unset AP>}/readiness-t1.log -- release-readiness-v1 missing, skipped or not enforced; no tag"
    say "READINESS-GATE $(grep -F "$need" "$AP/readiness-t1.log" | tail -n 1)"
    fi
    # D-02 (#8467): refuse a tag whose commit has no green push-run CI:workspace-test
    # (cancelled, failed, pull_request-only, or absent all exit non-zero in sha_checks.sh).
    SHA_CHECKS_EVENT=push bash "$REPO_ROOT/scripts/release/sha_checks.sh" "$gc" "CI:workspace-test" >> "$LOG" 2>&1 \
        || die "D-02: commit $gc has no green CI:workspace-test push run -- no tag"
    if rehearsal; then cut_tag_rehearsal "$t" "$mc"; return; fi
    # A push run is the quick test tier only: a real tag also needs a green FULL run of ci.yml (schedule or
    # workflow_dispatch) on exactly the commit being tagged. Not asked in a rehearsal, which cuts no tag: its
    # commit rarely has a full run, and stopping there would leave every later stage unrehearsed.
    local frc=0
    bash "$REPO_ROOT/scripts/release/sha_checks.sh" --full "$mc" >> "$LOG" 2>&1 || frc=$?
    [ "$frc" != 4 ] || die "D-02: the full run of commit $mc could not be read, so nothing is known about it -- no tag; run the tag step again (the reason is the last line of $LOG)"
    [ "$frc" = 0 ] || die "D-02: commit $mc has no green full CI run -- no tag: $(tail -n 1 "$LOG")"
    git tag -a "$t" -m "aprender $t" "$mc" >> "$LOG" 2>&1 || die "tag failed"
    # #4950 G1: the pre-push tag guard (#4944) refuses a release tag without its one-shot marker. Every
    # gate above has passed for exactly $mc, so arm that one tag for the next push, for 120 s, and push.
    bash "$REPO_ROOT/scripts/hooks/pre-push-tags.sh" --arm-release "$t" 120 >> "$LOG" 2>&1 || die "arming $t for the pre-push tag guard failed -- tag not pushed"
    git push origin "$t" >> "$LOG" 2>&1 || die "tag push failed"
}
# Rehearsal (H10: no tag): every gate above ran as on release day; the tag and its push are WOULD
# lines, and $AP/would-tag records "<tag> <commit>" for the steps that read the tag on release day.
cut_tag_rehearsal() {
    local t=$1 mc=$2
    say "WOULD git tag -a $t -m \"aprender $t\" $mc"
    say "WOULD git push origin $t"
    printf '%s %s\n' "$t" "$mc" > "$AP/would-tag" || die "cannot write $AP/would-tag"
}
# #6500: clean-room on the bump commit's sha BEFORE the tag exists. infra clean-room.yml takes a full sha as
# `ref` and prints `tested-sha:`; the run must be green and have tested exactly <sha>, or no tag is cut.
# The tag-time clean-room (step cleanroom) and the cascade's re-check stay. Guard: check_cleanroom_presha.sh.
cleanroom_on_sha() {
    local sha=$1 t0 crun="" jc="" jid shas
    t0=$(date -u +%s)  # bashrs disable-line=DET002
    gh workflow run clean-room.yml --repo "$INFRA" -f repos=aprender -f ref="$sha" >> "$LOG" 2>&1 || die "clean-room.yml dispatch on $sha failed -- no tag"
    sleep "$AP_SETTLE"
    for _ in 1 2 3; do
        crun=$(gh run list --repo "$INFRA" --workflow clean-room.yml --event workflow_dispatch --limit 10 --json databaseId,createdAt --jq "[.[] | select((.createdAt | fromdateiso8601) >= $t0 - 30)] | sort_by(.createdAt) | last | .databaseId // empty")
        [ -n "$crun" ] && break; sleep "$AP_POLL"
    done
    [ -n "$crun" ] || die "no clean-room.yml run appeared after the dispatch on $sha -- no tag"
    for _ in $(seq 1 48); do
        jc=$(gh run view "$crun" --repo "$INFRA" --json jobs --jq '.jobs[] | select(.name=="clean-room (aprender)") | select(.status=="completed") | "\(.conclusion) \(.databaseId)"' | head -1)
        [ -n "$jc" ] && break
        rw_read "$INFRA" "$crun" || :
        sleep "$AP_POLL"
    done
    jid=${jc#* }; jc=${jc%% *}
    [ "$jc" = success ] || die "clean-room (aprender) on $sha concluded '${jc:-absent}' (run $crun) -- no tag"
    shas=$(gh run view --job "$jid" --repo "$INFRA" --log 2>> "$LOG" | grep -oE 'tested-sha: [0-9a-f]{40}' | sort -u)
    [ "$shas" = "tested-sha: $sha" ] || die "clean-room run $crun tested '${shas//$'\n'/ }', not exactly $sha -- no tag"
    printf '%s\n' "$crun" > "$AP/cleanroom-presha-run-id" || die "cannot write $AP/cleanroom-presha-run-id"
    say "CLEANROOM-PRESHA GREEN on $sha, ahead of the tag (infra run $crun)"
}
if run_step tag; then
  git rev-parse -q --verify "refs/tags/$T" > /dev/null && die "tag $T already exists locally"
  [ -f "$AP/release_notes.md" ] || die "no $AP/release_notes.md (prepare_bump.sh writes it from CHANGELOG [$V])"
  if [ "$AP_POLICY" = 1 ]; then
    ap_known_failures "$AP/release_notes.md" || die "the known-failures list for the release notes could not be built (the ladder is unreadable) -- no tag"
    say "NOTES: known failures listed in $AP/release_notes.md under the standing release policy"
  fi
  # The publish dry run runs AHEAD of the tag. `--verify` builds every publishable crate's tarball
  # against the local overlay (= `cargo publish --dry-run` for the whole cascade). The worktree is the
  # release commit the tag will name, so this is the tarball the cascade uploads. A red here stops the
  # train before anything irreversible: no carry, no tag, no draft (#4287 follow-up, #4690).
  rm -f -- "${AP:?}/publish-dryrun-commit"
  bash scripts/release/rc_publish_gate.sh --verify "$WT" > "$AP/publish-dryrun.log" 2>&1; rc=$?
  tail -2 "$AP/publish-dryrun.log" >> "$STATUS"
  [ $rc -eq 0 ] || die "publish dry-run refused rc=$rc (1 = a tarball defect, 2 = could not measure; $AP/publish-dryrun.log) -- no tag"
  printf '%s\n' "$MC" > "$AP/publish-dryrun-commit"
  say "PUBLISH-DRYRUN green on $MC, ahead of the tag ($AP/publish-dryrun.log)"
  if rehearsal; then
    rm -f -- "${AP:?}/would-tag"
    cut_tag "$V" "$T" "$MC"
    say "WOULD gh release create $T --repo $REPO --verify-tag --draft --title \"aprender $V\" --notes-file $AP/release_notes.md"
    say "WOULD gh workflow run binary-release.yml --repo $REPO --ref $T -f tag=$T"
    say "REHEARSED the tag step for $T at $MC: WOULD lines only, nothing tagged, drafted or dispatched"
  else
  cleanroom_on_sha "$MC"
  cut_tag "$V" "$T" "$MC"
  say "TAGGED $T at $MC"
  gh release create "$T" --repo "$REPO" --verify-tag --draft --title "aprender $V" --notes-file "$AP/release_notes.md" >> "$LOG" 2>&1 || die "gh release create --draft failed"
  say "DRAFTED $T (not public until the publish step)"
  gh workflow run binary-release.yml --repo "$REPO" --ref "$T" -f tag="$T" >> "$LOG" 2>&1
  say "ASSET BUILD dispatched on $T"
  fi
fi


# 3b. cleanroom (T-3): dispatch paiml/infra clean-room.yml ON THE TAG (infra#621 ref input), record the
#     run id, wait, require the `clean-room (aprender)` job green. The run's own first step asserts
#     HEAD == the ref; cascade-publish.sh re-derives all of this fail-closed before T-4.
# Rehearsal: there is no tag to dispatch on. The night's cleanroom-cpu lane is LAB (#5147, #5151): it has no
# last green and no measured duration, so the rehearsal does not read it and records no run id. Release day
# is unchanged: clean-room on the tag stays a stop of this step and of the publish and cascade steps.
cleanroom_rehearsal() {
  say "WOULD gh workflow run clean-room.yml --repo $INFRA -f repos=aprender -f ref=$T"
  say "CLEANROOM not rehearsed: the nightly cleanroom-cpu lane is LAB (#5151); release day runs clean-room on the tag"
}
if run_step cleanroom; then
  if rehearsal; then
  cleanroom_rehearsal
  else
  # B2-cpu: paiml/infra clean-room.yml on the tag. Attach to a run already dispatched (cleanroom-attach) or dispatch.
  if [ -s "$AP/cleanroom-attach" ]; then
    crun=$(cat "$AP/cleanroom-attach"); say "CLEANROOM attached to run $crun"
  else
    t0=$(date -u +%s)  # bashrs disable-line=DET002
    gh workflow run clean-room.yml --repo $INFRA -f repos=aprender -f ref="$T" >> "$LOG" 2>&1 || die "clean-room.yml dispatch on $T failed"
    say "CLEANROOM dispatched on $T"
    sleep "$AP_SETTLE"; crun=""; for _ in 1 2 3; do
      crun=$(gh run list --repo $INFRA --workflow clean-room.yml --event workflow_dispatch --limit 10 --json databaseId,createdAt --jq "[.[] | select((.createdAt | fromdateiso8601) >= $t0 - 30)] | sort_by(.createdAt) | last | .databaseId // empty")
      [ -n "$crun" ] && break; sleep "$AP_POLL"
    done
    [ -n "$crun" ] || die "no clean-room.yml workflow_dispatch run appeared after the dispatch"
    say "CLEANROOM RUN $crun"
  fi
  # the JOB conclusion, not the run status: a sibling job that can never start must not hold the verdict hostage
  jc=""; for _ in $(seq 1 48); do
    jc=$(gh run view "$crun" --repo "$INFRA" --json jobs --jq '.jobs[] | select(.name=="clean-room (aprender)") | select(.status=="completed") | .conclusion' | head -1)
    [ -n "$jc" ] && break
    rw_read "$INFRA" "$crun" || :  # #4929: the runner-wait rule's read, inside this wait, at its cadence
    sleep "$AP_POLL"
  done
  # ANDON T1 (#6491): a red clean-room opens the next-patch bump PR at once; its outcome is logged, the stop below still holds
  [ "$jc" = success ] || [ -z "$jc" ] || say "ANDON-BUMP $(bash "$REPO_ROOT/scripts/release/cleanroom_red_bump.sh" "$T" "$crun" 2>> "$LOG" | tail -n 1)"
  [ "$jc" = success ] || die "clean-room (aprender) on $T concluded '${jc:-absent}' (run $crun)"
  say "B2-CPU GREEN on $T (infra run $crun)"
  printf '%s\n' "$crun" > "$AP/cleanroom-run-id"
  say "CLEANROOM GREEN on $T: B2-cpu infra run $crun on $MC"
  fi
fi

# 4. assets: the release run completes and all sixteen assets are on the release, checked by command
if run_step assets; then
  if rehearsal; then
  # no tag, so no binary-release run on it. The night's asset lane is LAB (#5147, #5152): it has no last
  # green and no measured duration, so the rehearsal does not read it. Release day checks the assets on the tag.
  say "ASSETS not rehearsed: the nightly assets lane is LAB (#5152); release day checks every asset on the tag"
  else
  run=""; for _ in 1 2 3 4 5; do
    run=$(gh run list --repo $REPO --workflow binary-release.yml --event workflow_dispatch --limit 10 --json databaseId,headBranch --jq ".[] | select(.headBranch==\"$T\") | .databaseId" | head -1)
    [ -n "$run" ] && break; sleep "$AP_POLL"
  done
  [ -n "$run" ] || die "no binary-release run for $T after 25 min"
  say "ASSET RUN $run"
  for _ in $(seq 1 48); do
    s=$(gh run view "$run" --repo $REPO --json status -q .status)
    [ "$s" = completed ] && break
    rw_read "$REPO" "$run" || :  # #4929: the runner-wait rule's read, inside this wait, at its cadence
    sleep "$AP_POLL"
  done
  c=$(gh run view "$run" --repo $REPO --json conclusion -q .conclusion)
  gh api "repos/$REPO/actions/runs/$run/jobs?per_page=100" --jq '.jobs[] | "  \(.name) = \(.conclusion)"' >> "$STATUS"
  [ "$c" = success ] || die "binary-release run $run concluded '$c' (jobs above)"
  say "ASSETS all present on $T (run $run)"
  fi
fi

# 5. preflight (R1-R6; R5 reads the pre-publish receipt in this worktree)
if run_step preflight; then
  : > "$AP/preflight-pass"   # the publish step reads this; a stale PASS from an earlier run must not survive
  # Under the standing release policy R7 judges CRUX smoke at the cut: the receipts the T-1 models step
  # measured at $MC (the tagged commit), with the certification committed in the bump. Nothing is
  # committed by hand after the bump to feed it.
  if rehearsal; then
    # no tag exists: R3 judges the tag the tag step would have made ("<tag> <commit>")
    PUBLISH_PREFLIGHT_WOULD_TAG=$(cat "$AP/would-tag" 2>/dev/null) && [ -n "$PUBLISH_PREFLIGHT_WOULD_TAG" ] \
      || die "rehearsal: no $AP/would-tag (the tag step names the tag it would make)"
    export PUBLISH_PREFLIGHT_WOULD_TAG
  fi
  if [ "$AP_POLICY" = 1 ]; then
    MODEL_LADDER_CRUX_DIR="$AP/models-t1" CRUX_CERT="$WT/evidence/crux/$V/prompt-certification.json" \
      bash scripts/check_publish_preflight.sh > "$AP/preflight.log" 2>&1; rc=$?
  else
    bash scripts/check_publish_preflight.sh > "$AP/preflight.log" 2>&1; rc=$?
  fi
  tail -3 "$AP/preflight.log" >> "$STATUS"
  [ $rc -eq 0 ] || die "publish preflight refused rc=$rc"
  printf 'PASS %s %s\n' "$T" "$MC" > "$AP/preflight-pass"
  say "PREFLIGHT PASS"
fi

# 5a. publish the GitHub release (#4690). publish_release <tag> <commit>: the draft made at the tag
# step goes public here and nowhere else, and only when this function has re-read each fact itself
# rather than trusting that an earlier step ran (a run started at `publish` skipped them all):
#   (a) clean-room: the recorded infra run's `clean-room (aprender)` job concluded success;
#   (b) preflight: the preflight step's PASS names exactly this tag and commit;
#   (c) assets: check_release_assets.sh <tag> exits 0 on the draft -- 1 (missing) and 2 (could not
#       read) both refuse; Unknown is not a pass;
#   (d) the release is still a draft: one made public outside the train is a STOP, not a no-op.
# scripts/check_release_draft_gated.sh runs the tag..publish steps against a stub gh that
# records the call order, plus a mutant per refusal.
publish_release() {
    local t=$1 mc=$2 crun="" jc d rc=0
    # Rehearsal: the preflight PASS names this tag and commit, and the edit is a WOULD line: there is no draft
    # to publish. The night's cleanroom-cpu and assets lanes are LAB (#5147: #5151, #5152) and are not read.
    if rehearsal; then
        grep -qxF "PASS $t $mc" "$AP/preflight-pass" 2>/dev/null || die "no preflight PASS for $t at $mc -- the release stays a draft"
        say "WOULD gh release edit $t --repo $REPO --draft=false --latest"
        return
    fi
    IFS= read -r crun < "$AP/cleanroom-run-id" 2>/dev/null || crun=""
    [ -n "$crun" ] || die "no clean-room run id recorded for $t -- the release stays a draft"
    jc=$(gh run view "$crun" --repo "$INFRA" --json jobs --jq '.jobs[] | select(.name=="clean-room (aprender)") | .conclusion' | head -n 1) || jc=""
    [ "$jc" = success ] || die "clean-room (aprender) run $crun reads '${jc:-unreadable}' -- the release stays a draft"
    grep -qxF "PASS $t $mc" "$AP/preflight-pass" 2>/dev/null || die "no preflight PASS for $t at $mc -- the release stays a draft"
    bash scripts/check_release_assets.sh "$t" > "$AP/assets-publish.log" 2>&1 || rc=$?
    [ "$rc" -eq 0 ] || die "check_release_assets.sh $t rc=$rc at publish (1 = missing, 2 = could not read) -- the release stays a draft"
    d=$(gh release view "$t" --repo "$REPO" --json isDraft -q .isDraft) || d=""
    [ "$d" = true ] || die "release $t reads isDraft='${d:-unreadable}' at publish: it is not the train's draft"
    gh release edit "$t" --repo "$REPO" --draft=false --latest >> "$LOG" 2>&1 || die "publishing the draft $t failed"
}
if run_step publish; then
  publish_release "$T" "$MC"
  if rehearsal; then
    say "REHEARSED the publish step for $T: preflight green (clean-room and assets are LAB nightly, #5151 #5152); nothing made public"
  else
  say "RELEASED $(gh release view "$T" --repo "$REPO" --json url -q .url) (clean-room, assets and preflight green before it went public)"
  fi
fi


# 5b. dryrun (T-4 receipt, operator 2026-09-17): the cascade's own --check on the tagged tree, recorded.
#     It is a RECEIPT, not a stop. APR-RELEASE-001 at the release commit says T-4 is "Unattended under
#     standing operator authorization (2026-09-17)" (spec line 174 and the T-4 row), 0.68.1 shipped that
#     way (attended_min 0), and the operator reconfirmed it verbatim on 2026-09-20: "tell agent to
#     auto-publish and never wait for me." The 0.68.2 run logged the old wording and did NOT stop
#     (TO=close), but the line read as a park and cost a minute of reading -- so it now says what it is.
if run_step dryrun; then
  # The receipt above is about not WAITING for the operator; a tarball that does not compile is a
  # defect, not a park. The `--verify` dry run ran in the tag step, ahead of the tag, on this same
  # commit. Its receipt must name exactly $MC: missing or another commit is red, never a skip.
  [ "$(cat "$AP/publish-dryrun-commit" 2>/dev/null)" = "$MC" ] \
    || die "no green publish dry-run receipt for $MC in $AP/publish-dryrun-commit (the tag step runs it ahead of the tag)"
  # #4950: the no-secrets-in-crates check (E19) runs on every rehearsal, on the packaged crates of $MC.
  # rc 0 green, 1 a finding, 2 not measured: anything but 0 stops the pass. Absent is never green.
  bash scripts/release/check_crate_contents.sh > "$AP/crate-contents.log" 2>&1 \
    || die "check_crate_contents.sh is not green at $MC (rc=$?; $AP/crate-contents.log) -- no secrets check, no publish"
  say "DRYRUN check_crate_contents.sh green at $MC"
  bash scripts/cascade-publish.sh --check > "$AP/cascade-check.log" 2>&1; rc=$?
  behind=$(grep -cE "\(want ${V//./\\.}\)" "$AP/cascade-check.log" || true)
  tail -3 "$AP/cascade-check.log" >> "$STATUS"
  say "DRYRUN cascade-publish.sh --check rc=$rc crates_behind=$behind ($AP/cascade-check.log)"
  say "DRYRUN-RECEIPT T-4 proceeds unattended (standing authorization 2026-09-17, reconfirmed by the operator 2026-09-20 \"never wait for me\"); receipts: $AP_DF_RECEIPT, tag $T, clean-room run $(cat "$AP/cleanroom-run-id" 2>/dev/null), assets, preflight, dry-run"
fi

# 6. crates.io cascade: multi-pass drain, then the check is the verdict (pass 1 exiting 1 is normal)
#    cascade-publish.sh re-runs check_publish_preflight.sh before every pass (F-9). Under the standing
#    release policy its R7 judges CRUX smoke, so the drain is handed the receipts step 5 judged: the
#    T-1 models step's, and the bump's certification (D4, P7 WIRE). Bare, R7 read the tree's
#    evidence/crux/<V>, which holds the certification and no receipts, and refused with the tag public.
if run_step cascade; then
  cascade_cleanroom_at_tag
  cascade_no_secret_green
  if [ "$AP_POLICY" = 1 ]; then
    MODEL_LADDER_CRUX_DIR="$AP/models-t1" CRUX_CERT="$WT/evidence/crux/$V/prompt-certification.json" \
      bash scripts/cascade-drain.sh --target "$V" --passes 30 > "$AP/cascade.log" 2>&1; rc=$?
  else
    bash scripts/cascade-drain.sh --target "$V" --passes 30 > "$AP/cascade.log" 2>&1; rc=$?
  fi
  say "CASCADE drain rc=$rc"
  bash scripts/cascade-publish.sh --check > "$AP/cascade-check.log" 2>&1; rc2=$?
  behind=$(grep -cE "\(want ${V//./\\.}\)" "$AP/cascade-check.log" || true)
  say "CASCADE check rc=$rc2 crates_behind=$behind"
  [ "$behind" = 0 ] || die "cascade incomplete: $behind crate(s) behind ($AP/cascade-check.log)"
  say "PUBLISHED $V on crates.io"
fi

# 7. install: the published crate installs on the train host. The post-publish dogfood is NOT here any
#    more (#3731): it judges the host receipts, and those are written by `hosts`, so it runs in
#    `postpub`, after them. Here it could only ever read receipts that did not exist yet.
if run_step install; then
  sleep "${RELEASE_INDEX_SETTLE_S:-180}"  # the sparse index lags a publish; the case table sets 0
  mkdir -p "$AP/install-tmp" "$AP/install-build"
  TMPDIR="$AP/install-tmp" CARGO_TARGET_DIR="$AP/install-build" \
    cargo install aprender --version "$V" --force > "$AP/install.log" 2>&1; rc=$?
  say "INSTALL cargo install aprender --version $V rc=$rc: $("$CARGO_BIN/apr" --version 2>&1 | head -1)"
  [ $rc -eq 0 ] && rm -rf -- "${AP:?}/install-tmp" "${AP:?}/install-build"
  [ $rc -eq 0 ] || die "post-publish install failed"
fi

# 8. hosts: the RELEASE ASSET (not a local build) downloads, verifies and runs on gx10 and yoga; the
#    installer runs on intel and gx10; and every host in the multi-platform gate's matrix produces
#    its post-publish receipt in the gate's schema (#3731).
#    INFRASTRUCTURE IS NEVER A HOST VERDICT (#3544 item 4). The receipt dir is created before the
#    first write, and every write target is proved writable before a host runs into it, so a missing
#    dir is ONE error naming the dir -- measured 2026-09-20 (v0.68.2): with no dir, every
#    `> $AP/receipts/...` failed and four green hosts were reported as four failed receipts. An ssh
#    that cannot connect (rc 255) and a host that returns no parseable receipt are INFRA lines too,
#    kept apart from the host count. Either kind still STOPs the train: fail closed, honestly named.
if run_step hosts; then
  RDIR="$AP/receipts"
  mkdir -p "$RDIR/dogfood" || die "INFRA cannot create the receipt dir $RDIR/dogfood -- no host was judged"
  # receipt_to <file>: <file> can be written, or the step dies naming the directory it could not write
  receipt_to() { : > "$1" 2> /dev/null || die "INFRA the receipt dir $(dirname "$1") is missing or unwritable -- a write into it failed, so no host was judged (not a host verdict)"; }
  fails=0; infra=""
  SSH_FAILED=255  # ssh(1) exits 255 when IT failed (no route, refused, auth) -- never the remote command's verdict
  while IFS= read -r hp; do
    set -- $hp; h=$1; tgt=$2; a="apr-$T-$tgt-cuda"
    receipt_to "$RDIR/$h.txt"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "bash -s" > "$RDIR/$h.txt" 2>&1 <<HOST
set -e; d=\$(mktemp -d); cd "\$d"
u=https://github.com/$REPO/releases/download/$T
curl -sSfLO "\$u/$a.tar.gz"; curl -sSfLO "\$u/$a.tar.gz.sha256"
sha256sum -c "$a.tar.gz.sha256"; tar xzf "$a.tar.gz"
# a promoted final (#4286) keeps its rc's top directory: take the one apr-v* dir
set -- ./apr-v*/apr; [ \$# -eq 1 ] && [ -f "\$1" ] || { echo "expected one apr in the archive, found: \$*"; exit 1; }; b=\$1
echo "version: \$("\$b" --version | head -1)"
echo "devices:"; "\$b" devices --json || echo "(apr devices --json failed)"
cd /; rm -rf -- "\$d"
HOST
    rc=$?
    if [ "$rc" -eq "$SSH_FAILED" ]; then infra="$infra $h(ssh-255)"; say "INFRA $h unreachable: ssh rc=255 -- not a host verdict"; continue; fi
    say "HOST $h rc=$rc: $(grep -m1 '^version:' "$RDIR/$h.txt")"
    [ $rc -eq 0 ] || fails=$((fails + 1))
  done <<< "$(printf '%s\n' "$ASSET_HOSTS" | tr '|' '\n')"
  # T-2 installer rows (APR-RELEASE-001 §4, 2026-09-16, #3366): install.sh at THE TAG, on a clean intel
  # (x86_64) and a clean gx10 (aarch64): asset resolves, sha256 verifies (the script refuses otherwise),
  # `apr --version` prints the version. Fetched from the URL the script advertises, pinned to the tag.
  while IFS= read -r hv; do
    set -- $hv; h=$1; variant=$2
    receipt_to "$RDIR/install-$h.txt"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "bash -s" > "$RDIR/install-$h.txt" 2>&1 <<HOST
set -e; d=\$(mktemp -d); export INSTALL_DIR="\$d/bin"
curl -LsSf https://raw.githubusercontent.com/$REPO/$T/scripts/install.sh | sh -s -- --version $T $variant  # bashrs disable-line=SEC002,SEC008,SEC015
v=\$("\$INSTALL_DIR/apr" --version | head -1); echo "installer: \$v"
case "\$v" in *"$V"*) ;; *) echo "VERSION MISMATCH: \$v"; exit 1;; esac
cd /; rm -rf -- "\$d"
HOST
    rc=$?
    if [ "$rc" -eq "$SSH_FAILED" ]; then infra="$infra install-$h(ssh-255)"; say "INFRA $h unreachable: ssh rc=255 -- not a host verdict"; continue; fi
    say "INSTALLER $h rc=$rc: $(grep -m1 '^installer:' "$RDIR/install-$h.txt")"
    [ $rc -eq 0 ] || fails=$((fails + 1))
  done <<< "$(printf '%s\n' "$INSTALLER_HOSTS" | tr '|' '\n')"
  # The post-publish host receipts (#3731, #3544 item 2). The matrix is READ from the gate that
  # judges it (check_multiplatform_dogfood.sh HOSTS), never listed a second time here. Each host runs
  # scripts/release/host_receipt.sh from a KIT archived from the release commit -- never its own
  # checkout (gx10's was 24 days stale) -- in parallel; the train host runs it locally, the rest over
  # ssh. Its GPU measurements queue at --gpu-prio 1: these receipts are release-blocking (rule rev 5).
  # A receipt's CONTENT is judged by the gate in `postpub`, not here: here a host either returned
  # a parseable receipt for ($V, itself), or it is an INFRA line.
  rhosts=$(matrix_hosts)
  [ -n "$rhosts" ] || die "INFRA cannot read the HOSTS matrix from scripts/check_multiplatform_dogfood.sh"
  train_host="$TRAIN_HOST"
  # The kit is the release commit's manifest and its WHOLE scripts/ tree (~1.5 MB gzipped): the block
  # producers source and read helpers beside them, and a hand-kept file list had already drifted --
  # the 0.68.2 first-green run's parity died on gx10 with "scripts/perf_isolation.sh: No such file".
  # It also carries the JSON TWINS of the two YAML files the block helpers read (scripts/lib/yaml_twin.py),
  # written HERE, where PyYAML exists: mini's python3 cannot import yaml, and the twins let it read them
  # with the standard library. Twins live only in the kit, never in the tree, so they cannot drift.
  receipt_to "$RDIR/kit.tar"
  ks="$RDIR/kit"
  if [ -n "$ks" ] && [ "$ks" != "/" ]; then rm -rf -- "$ks"; fi
  mkdir -p "$RDIR/kit" || die "INFRA cannot create the kit dir $RDIR/kit"
  git archive --format=tar "$MC" -- Cargo.toml scripts | tar -C "$ks" -xf - \
    && ( cd "$ks" && python3 scripts/lib/yaml_twin.py write scripts/perf-matrix.yaml scripts/perf-receipt-fields.yaml ) >> "$LOG" 2>&1 \
    && tar -C "$ks" -cf "$RDIR/kit.tar" . \
    || die "INFRA cannot build the host-receipt kit (with its JSON twins) from $MC"
  rpids=""
  for h in $rhosts; do
    receipt_to "$RDIR/dogfood/$h.out"
    if [ "$h" = "$train_host" ]; then
      bash "$REPO_ROOT/scripts/release/kit_receipt_run.sh" "$RDIR/kit.tar" "$V" "$h" > "$RDIR/dogfood/$h.out" 2>&1 &
    else
      ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" \
        'd=$(mktemp -d) || exit 2; tar -C "$d" -xf - || exit 2; bash "$d/scripts/release/host_receipt.sh" '"$V $h"' --gpu-prio 1; rc=$?; if [ -n "$d" ] && [ "$d" != "/" ]; then rm -rf -- "$d"; fi; exit $rc' \
        < "$RDIR/kit.tar" > "$RDIR/dogfood/$h.out" 2>&1 &
    fi
    rpids="$rpids $h:$!"
  done
  for hp in $rpids; do
    h=${hp%%:*}; wait "${hp#*:}"; rc=$?
    if [ "$rc" -eq "$SSH_FAILED" ] && [ "$h" != "$train_host" ]; then infra="$infra receipt-$h(ssh-255)"; say "INFRA $h unreachable: ssh rc=255, no receipt -- not a host verdict"; continue; fi
    # parsed, never grepped: the ---RECEIPT--- block must be JSON naming this host and this version
    # (python, never jq: with its exit-status flag, jq 1.6 passes an absent receipt, #3554)
    line=$(python3 - "$RDIR/dogfood/$h.out" "$h" "$V" "$RDIR/dogfood/$h.json" <<'PY'
import json, sys
out, h, v, dst = sys.argv[1:5]
lines = open(out, errors="replace").read().splitlines()
try:
    a = lines.index(f"---RECEIPT {h}---"); b = lines.index("---END RECEIPT---", a)
except ValueError:
    print(f"no receipt block in {out} (last line: {(lines[-1] if lines else '<empty>')})"); sys.exit(3)
try:
    r = json.loads("\n".join(lines[a + 1:b]))
except ValueError as e:
    print(f"the receipt block does not parse: {e}"); sys.exit(3)
if not isinstance(r, dict) or r.get("host") != h or r.get("version_tested") != v:
    print(f"the receipt names host={r.get('host') if isinstance(r, dict) else '?'} version={r.get('version_tested') if isinstance(r, dict) else '?'}, not {h} {v}"); sys.exit(3)
json.dump(r, open(dst, "w"), indent=2); open(dst, "a").write("\n")
blk = lambda k: "yes" if r.get(k) else ("refused" if r.get(k + "_attempt") else "none")
print(f"install_rc={r.get('install_rc')} generate={'sane' if (r.get('generate') or {}).get('output_sane') else ('present' if r.get('generate') else 'null')} "
      f"bench={blk('bench')} parity={blk('parity')} unmeasured={len(r.get('unmeasured') or [])}")
PY
    ); prc=$?
    if [ $prc -ne 0 ]; then infra="$infra receipt-$h"; say "INFRA $h returned no receipt (host_receipt rc=$rc): $line -- not a host verdict"; continue; fi
    say "HOST-RECEIPT $h $line ($RDIR/dogfood/$h.json)"
  done
  [ -z "$infra" ] || die "INFRA fault(s):$infra -- infrastructure, not host verdicts; $fails host/installer receipt(s) failed besides ($RDIR/)"
  [ $fails -eq 0 ] || die "$fails host/installer receipt(s) failed ($RDIR/)"
fi

# 8b. postpub (#3731; #3544 item 1): the post-publish dogfood, AFTER `hosts`, reading the receipts that
#     step just wrote (DOGFOOD_RECEIPTS_DIR; the tag's tree cannot contain files made after it). FAIL
#     CLOSED: a NO-GO is a STOP, not a line in a log. And the receipt is read, not only the rc: a
#     DEFER that survives into post-publish is RED even if something upstream exits 0 over it.
if run_step postpub; then
  [ -d "$AP/receipts/dogfood" ] || die "INFRA no $AP/receipts/dogfood -- the hosts step has not run, so there is nothing to judge"
  if [ "$AP_POLICY" = 1 ]; then
    DOGFOOD_RECEIPTS_DIR="$AP/receipts/dogfood" \
      MODEL_LADDER_CRUX_DIR="$AP/models-t1" CRUX_CERT="$WT/evidence/crux/$V/prompt-certification.json" \
      bash scripts/dogfood.sh --phase post-publish > "$AP/dogfood-post-publish.log" 2>&1; rc=$?
  else
    DOGFOOD_RECEIPTS_DIR="$AP/receipts/dogfood" bash scripts/dogfood.sh --phase post-publish > "$AP/dogfood-post-publish.log" 2>&1; rc=$?
  fi
  grep -E 'VERDICT' "$AP/dogfood-post-publish.log" >> "$STATUS"
  [ $rc -eq 0 ] || die "post-publish dogfood NO-GO rc=$rc ($AP/dogfood-post-publish.log)"
  line=$(python3 - "$PWD/.dogfood" "$MC" <<'PY'
import glob, json, os, sys
d, mc = sys.argv[1:3]
rs = []
for p in sorted(glob.glob(os.path.join(d, "receipt-*.json"))):
    try: r = json.load(open(p))
    except ValueError: continue
    if r.get("phase") == "post-publish" and r.get("commit") == mc: rs.append((p, r))
if not rs: print(f"no post-publish receipt for {mc} under {d}"); sys.exit(1)
p, r = rs[-1]
if r.get("verdict") != "GO": print(f"{os.path.basename(p)} verdict={r.get('verdict')}"); sys.exit(1)
if r.get("deferred"): print(f"{os.path.basename(p)} still DEFERS {', '.join(r['deferred'])} after the publish"); sys.exit(1)
print(os.path.basename(p))
PY
  ) || die "post-publish dogfood refused on its receipt: $line"
  say "DOGFOOD post-publish GO at $MC ($line; host receipts $AP/receipts/dogfood)"
  # A block that runs as REPORT is named in the release notes, never only in a log (cop ruling on
  # #3731): the gate's REPORT rows over these same receipts are appended to the release, once.
  DOGFOOD_RECEIPTS_DIR="$AP/receipts/dogfood" bash scripts/check_multiplatform_dogfood.sh > "$AP/multiplatform.log" 2>&1
  grep -E '^REPORT ' "$AP/multiplatform.log" > "$AP/multiplatform-report.txt" || true
  if [ -s "$AP/multiplatform-report.txt" ]; then
    gh release view "$T" --repo $REPO --json body -q .body > "$AP/release-notes.md" \
      || die "cannot read the $T release notes to name its REPORT rows ($AP/multiplatform-report.txt)"
    if ! grep -qF '## Post-publish host receipts' "$AP/release-notes.md"; then
      { printf '\n## Post-publish host receipts: rows that ran as REPORT\n\n'; sed 's/^REPORT */- /' "$AP/multiplatform-report.txt"; } >> "$AP/release-notes.md"
      gh release edit "$T" --repo $REPO --notes-file "$AP/release-notes.md" >> "$LOG" 2>&1 \
        || die "cannot write the REPORT rows into the $T release notes ($AP/multiplatform-report.txt)"
    fi
    say "REPORT rows named in the $T release notes: $(grep -c . "$AP/multiplatform-report.txt")"
  fi
fi

# 8c. ledger (#3731, cop ruling 2026-09-21): the host receipts and the ledger record leave $AP -- which
#     is reclaimable -- on a `ledger/<V>` branch, with a PR opened UNARMED (the cop folds and arms it).
#     A ledger left as a hand step is how 0.68.x ledgers went missing, so a ledger that cannot be
#     committed, pushed or opened STOPs the train here, before `close` declares it done. Never a
#     force push: a re-run builds on the branch it already pushed.
if run_step ledger; then
  nrec=0; for f in "$AP"/receipts/dogfood/*.json; do [ -f "$f" ] && nrec=$((nrec + 1)); done
  [ "$nrec" -gt 0 ] || die "INFRA no host receipts under $AP/receipts/dogfood -- the hosts step has not run, so there is nothing to ledger"
  day=$(date -u +%F)  # bashrs disable-line=DET002
  python3 "$REPO_ROOT/scripts/release/ledger.py" "$AP" "$MC" "$T" "$V" "$STATUS" >> "$LOG" 2>&1 || die "ledger.py wrote no ledger record ($LOG)"
  rec="$AP/${MC:0:9}-lambda-vector-train.json"
  [ -s "$rec" ] || die "no ledger record at $rec"
  # the clean-room run id and sha the cascade proved before it published (cascade_cleanroom_at_tag)
  [ -s "$AP/cascade-cleanroom.json" ] || die "no $AP/cascade-cleanroom.json -- the cascade did not prove clean-room on $MC; nothing ledgered"
  folded=$(jq --slurpfile c "$AP/cascade-cleanroom.json" '. + {cascade_cleanroom: $c[0]}' "$rec") && printf '%s\n' "$folded" > "$rec" \
    || die "cannot fold the clean-room run id into $rec"
  lb="ledger/$V"; lw="$AP/ledger-wt"; lbase=origin/main
  git fetch -q origin main >> "$LOG" 2>&1 || die "fetch of main failed; nothing ledgered"
  if git ls-remote --exit-code --heads origin "$lb" > /dev/null 2>&1; then
    git fetch -q origin "+refs/heads/$lb:refs/remotes/origin/$lb" >> "$LOG" 2>&1 || die "fetch of the existing $lb failed"
    lbase="origin/$lb"
  fi
  if [ -d "$lw" ]; then git worktree remove --force "$lw" >> "$LOG" 2>&1 || die "cannot remove the stale $lw"; fi
  git worktree add -q -B "$lb" "$lw" "$lbase" >> "$LOG" 2>&1 || die "cannot create the $lb worktree at $lw"
  mkdir -p "$lw/evidence/dogfood/$V" "$lw/docs/build-ledger/$day" \
    && cp -- "$AP"/receipts/dogfood/*.json "$lw/evidence/dogfood/$V/" && cp -- "$rec" "$lw/docs/build-ledger/$day/" \
    || die "cannot stage the receipts and the ledger record in $lw"
  git -C "$lw" add -- "evidence/dogfood/$V" "docs/build-ledger/$day" || die "git add failed in $lw"
  if ! git -C "$lw" diff --cached --quiet; then
    git -C "$lw" commit -q -m "ledger: $V release train -- $nrec host receipt(s) + the train record (#3731)" >> "$LOG" 2>&1 || die "the ledger commit failed in $lw"
  fi
  git -C "$lw" push -q origin "$lb" >> "$LOG" 2>&1 || die "cannot push $lb: the receipts exist only in $AP"
  lpr=$(gh pr list --repo $REPO --head "$lb" --state open --json number -q '.[0].number') || die "cannot list the PRs of $lb"
  if [ -z "$lpr" ]; then
    lpr=$(gh pr create --repo $REPO --base main --head "$lb" --title "ledger: $V release train receipts" \
      --body "The $T release train's ledger, opened by scripts/release/autopilot.sh (#3731): evidence/dogfood/$V/ holds the $nrec post-publish host receipt(s) the train produced and judged, and docs/build-ledger/$day/ holds the train record. Opened UNARMED; the cop folds and arms it. Refs #$EPIC") \
      || die "cannot open the ledger PR for $lb"
  fi
  say "LEDGER PR $lpr ($lb): evidence/dogfood/$V/ ($nrec receipt(s)) + docs/build-ledger/$day/ -- opened unarmed"
fi

# 9. close: the epic hears the receipts and closes once it is the last open item; then the milestone
if run_step close; then
  # PMAT-5306 (operator 2026-10-30): a tag alone is not a release. Neither the epic nor the milestone closes until crates.io shows $V.
  # shellcheck source=scripts/release/lib_crates_io.sh
  . "$REPO_ROOT/scripts/release/lib_crates_io.sh" || die "cannot source lib_crates_io.sh: milestone and epic stay open"
  crates_io_close_gate aprender "$V" || die "crates.io does not show $V: milestone and epic stay open"
  # SEC010 (bashrs-gate): read the run id with the read builtin, not $(cat "$AP/…") -- AP is derived
  # now (#3655), so a cat over it inside the message is flagged as a path-traversal risk.
  cleanroom_run_id=unknown; IFS= read -r cleanroom_run_id < "$AP/cleanroom-run-id" 2>/dev/null || cleanroom_run_id=unknown
  gh issue comment "$EPIC" --repo $REPO --body "$T released: $(gh release view "$T" --repo $REPO --json url -q .url). Receipts: $AP_DF_CLOSE, all release assets verified by \`scripts/check_release_assets.sh $T\`, crates.io cascade complete, the CUDA asset downloaded, verified and run on gx10 and yoga. clean-room (aprender) green on the tag (run ${cleanroom_run_id}), install.sh receipts on intel and gx10, post-publish dogfood GO over the host receipts of every host in the multi-platform matrix. Logs: $AP on $(hostname)." >> "$LOG" 2>&1 || say "WARN epic comment failed"
  # The epic is IN the milestone, so "0 open items" could never hold while it was open, and nothing
  # here closed it: 0.68.2's #3477 was closed by hand (#3708). Every OTHER item must be closed first;
  # then the epic, then the milestone. Any other open item refuses both.
  others=$(gh api "repos/$REPO/issues?milestone=$MS&state=open&per_page=100" --paginate --jq ".[] | select(.number != $EPIC) | .number" | tr '\n' ' ') \
    || die "cannot read milestone $V's open items; closing neither the epic nor the milestone"
  [ -z "${others// /}" ] || die "milestone $V still has open item(s) besides epic #$EPIC: $others; closing neither"
  estate=$(gh issue view "$EPIC" --repo $REPO --json state -q .state) || die "cannot read epic #$EPIC's state"
  if [ "$estate" = OPEN ]; then
    gh issue close "$EPIC" --repo $REPO --reason completed >> "$LOG" 2>&1 || die "closing epic #$EPIC failed"
    say "EPIC #$EPIC closed"
  fi
  open=$(gh api "repos/$REPO/milestones/$MS" --jq .open_issues); [ "$open" = 0 ] || die "milestone $V still has $open open item(s) after the epic; not closing"
  gh api -X PATCH "repos/$REPO/milestones/$MS" -f state=closed >> "$LOG" 2>&1 && say "MILESTONE $V closed"
  # the ledger record and the host receipts were committed and opened as a PR by the `ledger` step (#3731)
  say "DONE $V released, published, installed, receipts taken"
fi
