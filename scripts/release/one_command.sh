#!/usr/bin/env bash
# one_command.sh -- one-command release (KZ-001 b, aprender#6729). Called by .github/workflows/release.yml.
#   one_command.sh <X.Y.Z> [dry_run 0|1] <green-nightly-sha>   (T5: arg 3 is required; never main HEAD)
# bump on release/X.Y.Z -> clean-room (infra) on THAT sha -> CRUX bundle on nightly-evidence -> tag that sha -> publish. Fail-closed: no verdict,
# a red verdict, or a verdict on another sha means no tag and no publish. dry_run stops after the bump (WOULD lines).
# Never --force, never --no-verify, no tag delete or move. Seams for the case table: ONE_CMD_{BUMP,ARM,PUBLISH,CRUX,TMP,POLL}.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V="${1:?usage: one_command.sh <X.Y.Z> [dry_run 0|1]}"; DRY="${2:-0}"
[[ $V =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "STOP bad version '$V'" >&2; exit 2; }
INFRA="${ONE_CMD_INFRA:-paiml/infra}"; POLL="${ONE_CMD_POLL:-300}"; T="v$V"; BR="release/$V"
BUMP="${ONE_CMD_BUMP:-bash scripts/bump-version.sh}"; PUBLISH="${ONE_CMD_PUBLISH:-bash scripts/cascade-publish.sh}"
CRUX="${ONE_CMD_CRUX:-bash $HERE/crux_bundle_wait.sh}"
SHACHECKS="${ONE_CMD_SHACHECKS:-bash $HERE/sha_checks.sh}"
ARM="${ONE_CMD_ARM:-bash scripts/hooks/pre-push-tags.sh --arm-release}"
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }  # bashrs disable-line=DET002
die() { say "STOP $*"; exit 1; }
# The tag commit needs a green full run. The judge's 4 is a failed read, not a verdict; only 0 goes on.
full_run() {
    local rc=0
    $SHACHECKS --full "$SHA" || rc=$?
    [ "$rc" != 4 ] || die "the full run of the tag commit $SHA could not be read, so nothing is known about it; no tag, run this again"
    [ "$rc" = 0 ] || die "no green full CI run on the tag commit $SHA, and a new commit on $BR cannot get one; no tag; release from main with: bash scripts/release/prepare_bump.sh $V (then --ship, then the autopilot.sh line it prints)"
}
# APR-RELEASE-TRAIN T5: the release builds from the green nightly sha it is handed (arg 3), never main HEAD, so
# feature PRs keep merging while it runs. NEXTDEV opens the X.(Y+1).0-dev bump on main the moment the tag is pushed.
BASE="${3:-}"; NEXTDEV="${ONE_CMD_NEXTDEV:-bash scripts/release/next_dev_bump.sh}"
[[ $BASE =~ ^[0-9a-f]{40}$ ]] || { echo "STOP no green nightly sha (arg 3, 40 hex); a release never builds from main HEAD" >&2; exit 2; }
git merge-base --is-ancestor "$BASE" origin/main || die "$BASE is not on origin/main"
git checkout -q -b "$BR" "$BASE" || die "cannot create $BR at $BASE"
$BUMP "$V" || die "bump $V failed"
git commit -q -am "chore(release): bump to $V" || die "bump commit failed"
SHA=$(git rev-parse HEAD) || die "no sha"
say "BUMP $V at $SHA on $BR"
if [ "$DRY" = 1 ]; then
  say "WOULD push $BR; clean-room ref=$SHA; git tag -a $T $SHA; push $T; $PUBLISH; carry PR to main"; exit 0
fi
# Asked here as well, before the push and the long checks: a commit made just now has no full run.
full_run # early
git push -q origin "$BR" || die "push $BR failed"
id="" c=""
if [ "${ONE_CMD_REUSE_CLEANROOM:-1}" = 1 ]; then
  for cand in $(gh run list --repo "$INFRA" --workflow clean-room.yml --status success --limit 10 --json databaseId --jq '.[].databaseId // empty'); do
    cand_c=$(gh run view "$cand" --repo "$INFRA" --json jobs --jq '.jobs[]|select(.name=="clean-room (aprender)" and .status=="completed")|.conclusion' | head -1)
    [ "$cand_c" = success ] || continue
    cand_sha=$(gh run view "$cand" --repo "$INFRA" --log | sed -n 's/.*tested-sha: *\([0-9a-f]\{40\}\)\r*$/\1/p' | head -1)
    if [ "$cand_sha" = "$SHA" ]; then
      id="$cand"; c=success
      say "CLEANROOM REUSE run $id on $SHA"
      break
    fi
  done
fi
if [ -z "$id" ]; then
  t0=$(date -u +%s)  # bashrs disable-line=DET002
  gh workflow run clean-room.yml --repo "$INFRA" -f repos=aprender -f ref="$SHA" -f target_sha="$SHA" -f mode=cpu || die "clean-room dispatch failed"
  sleep "$POLL"
  for _ in 1 2 3 4 5 6; do
    id=$(gh run list --repo "$INFRA" --workflow clean-room.yml --event workflow_dispatch --limit 10 --json databaseId,createdAt \
         --jq "[.[]|select((.createdAt|fromdateiso8601)>=$t0-30)]|sort_by(.createdAt)|last|.databaseId // empty")
    [ -n "$id" ] && break; sleep "$POLL"
  done
  [ -n "$id" ] || die "no clean-room run appeared for $SHA"
  for _ in $(seq 1 "${ONE_CMD_TRIES:-3}"); do
    c=$(gh run view "$id" --repo "$INFRA" --json jobs --jq '.jobs[]|select(.name=="clean-room (aprender)" and .status=="completed")|.conclusion' | head -1)
    [ -n "$c" ] && break; sleep "$POLL"
  done
fi
[ "$c" = success ] || die "clean-room (aprender) run $id concluded '${c:-absent}'; no tag"
tested=$(gh run view "$id" --repo "$INFRA" --log | sed -n 's/.*tested-sha: *\([0-9a-f]\{40\}\)\r*$/\1/p' | head -1)
[ "$tested" = "$SHA" ] || die "clean-room run $id tested '${tested:-nothing}', not $SHA; no tag"
say "CLEANROOM GREEN run $id on $SHA"
TMP=$(mktemp -d -p "${ONE_CMD_TMP:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}}" onecmd.XXXXXX) || die "no scratch dir"
trap 'rm -rf -- "${TMP:?}"' EXIT
CRUX_DIR="$TMP/models-crux/$SHA"
$CRUX --version "$V" --sha "$SHA" --out "$CRUX_DIR" --require-cert || die "CRUX bundle gate refused $T at $SHA; no tag"
# D-02 (#8467): enforce the 2-commit release chain:
#   (1) SHA^ == BASE (bump commit is a direct single-commit child of main-branch BASE)
#   (2) --no-renames diff(BASE..SHA) touches only bump/prepare_bump target paths:
#       Cargo.toml, Cargo.lock, CHANGELOG.md, docs/roadmaps/roadmap.yaml (#6270),
#       crates/*/Cargo.toml (excl. crates/facades/Cargo.toml), crates/*/README.md,
#       crates/facades/*/Cargo.toml, crates/facades/Cargo.lock,
#       crates/aprender-serve/tests/fixtures/wasm32-engine/Cargo.lock (#7073)
#   (3) BASE has a green push-run CI:workspace-test (while SHA passed clean-room + CRUX above).
[ "$(git rev-parse "${SHA}^")" = "$BASE" ] || die "D-02: bump commit $SHA parent is not $BASE; no tag"
NON_VER=$(git diff --no-renames --name-only "$BASE" "$SHA" | awk '
  /^crates\/facades\/Cargo\.toml$/ { print; next }
  /^(Cargo\.(toml|lock)|CHANGELOG\.md|docs\/roadmaps\/roadmap\.yaml|crates\/[^/]+\/(Cargo\.toml|README\.md)|crates\/facades\/([^/]+\/Cargo\.toml|Cargo\.lock)|crates\/aprender-serve\/tests\/fixtures\/wasm32-engine\/Cargo\.lock)$/ { next }
  { print }
')
[ -z "$NON_VER" ] || die "D-02: bump commit $SHA touched non-bump file(s): $NON_VER; no tag"
SHA_CHECKS_EVENT=push $SHACHECKS "$BASE" "CI:workspace-test" || die "D-02: base commit $BASE has no green CI:workspace-test push run; no tag"
# The commit to be TAGGED needs a green full run of ci.yml too. $SHA is the bump commit made above on $BR, and ci.yml
# runs its heavy jobs on main only, so it has none: this way refuses until what is tagged is a commit of main.
full_run # before the tag
git tag -a "$T" -m "aprender $T" "$SHA" || die "tag failed"
$ARM "$T" 120 || die "arming $T failed"
git push origin "$T" || die "tag push failed"
say "TAG $T at $SHA"
late=0; $NEXTDEV "$V" || { say "ANDON next-dev bump after $T failed; publish continues"; late=1; }
export MODEL_LADDER_CRUX_DIR="$CRUX_DIR" CRUX_CERT="$PWD/evidence/crux/$V/prompt-certification.json"
$PUBLISH || die "publish failed after tag $T (tag stays; crates.io is the truth)"
say "PUBLISHED $T"
[ "$late" = 0 ] || die "published $T, but the next-dev bump PR was not opened"
