#!/usr/bin/env bash
# falsify_one_command.sh -- case table for scripts/release/one_command.sh (KZ-001 b, aprender#6729)
#   bash scripts/release/falsify_one_command.sh     # exit 0 = every row held
# one_command.sh runs: bump -> clean-room on the bump sha -> tag -> publish. All of git, gh, bump and
# publish are stubs on PATH that append their argv to $CALLS; nothing real is touched.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 2
SRC="${ONE_CMD_SRC:-$HERE/one_command.sh}"
if [ "${1:-}" = --mutants ]; then
  M=$(mktemp -d) || exit 2; trap 'rm -rf -- "${M:?}"' EXIT; miss=0
  mut() { sed "$2" "$HERE/one_command.sh" > "$M/m.sh"; cmp -s "$HERE/one_command.sh" "$M/m.sh" && { echo "MUTANT $1 did not apply"; miss=$((miss+1)); return; }
    ONE_CMD_SRC="$M/m.sh" bash "$0" > /dev/null 2>&1 && { echo "MUTANT $1 SURVIVED"; miss=$((miss+1)); }; }
  mut sha-check-dropped 's/^\[ "\$tested" = "\$SHA" \] .*$/:/'
  mut first-match-unanchored "s/^tested=.*\$/tested=\$(gh run view \"\$id\" --repo \"\$INFRA\" --log | sed -n 's\/.*tested-sha: *\/\/p' | head -1)/"
  mut success-check-dropped 's/^\[ "\$c" = success \] .*$/:/'
  mut dry-run-ignored 's/^if \[ "\$DRY" = 1 \]; then$/if false; then/'
  mut tag-before-verdict 's/^git push -q origin "\$BR".*$/git tag -a "$T" -m x "$SHA"/'
  mut crux-check-dropped 's/^\$CRUX --version.*$/:/'
  mut shachecks-dropped 's/^SHA_CHECKS_EVENT=push \$SHACHECKS .*$/:/'
  mut full-run-check-dropped 's/^full_run # before the tag$/:/'
  mut full-run-refusal-dropped 's/^    \[ "\$rc" = 0 \] || die.*$/    :/'
  mut failed-read-not-said '/^    \[ "\$rc" != 4 \] || die/d'
  mut full-run-asked-of-base 's/^    \$SHACHECKS --full "\$SHA"/    $SHACHECKS --full "$BASE"/'
  mut early-full-run-check-dropped 's/^full_run # early$/:/'
  hmut() { sed '/release from main with/{n;d}' "$HERE/../$2" > "$M/h.sh"; cmp -s "$HERE/../$2" "$M/h.sh" && { echo "MUTANT $1 did not apply"; miss=$((miss+1)); return; }
    env "$3=$M/h.sh" bash "$0" > /dev/null 2>&1 && { echo "MUTANT $1 SURVIVED"; miss=$((miss+1)); }; }
  hmut release-sh-goes-on release.sh RELEASE_SRC
  hmut stack-release-sh-goes-on stack_release.sh STACK_SRC
  mut parent-check-dropped 's/^\[ "\$(git rev-parse "\${SHA}\^")" = "\$BASE" \] .*$/:/'
  mut nonver-check-dropped 's/^\[ -z "\$NON_VER" \] .*$/:/'
  mut norenames-dropped 's/git diff --no-renames --name-only/git diff --name-only/'
  mut tag-before-crux 's/^\$CRUX --version.*$/git tag -a "$T" -m x "$SHA"/'
  mut crux-dir-not-handed 's/^export MODEL_LADDER_CRUX_DIR="\$CRUX_DIR" /export /'
  mut cert-not-handed 's/ CRUX_CERT="\$PWD\/evidence\/crux\/\$V\/prompt-certification\.json"$//'
  # T5: built from the handed nightly sha, never main HEAD; next-dev bump opened after the tag, and its failure is red
  mut base-ignored 's/^git checkout -q -b "\$BR" "\$BASE"/git checkout -q -b "$BR"/'
  mut base-shape-unchecked 's/^\[\[ \$BASE =~ .*$/:/'
  mut base-off-main-allowed 's/^git merge-base --is-ancestor .*$/:/'
  mut next-dev-skipped 's/^late=0; \$NEXTDEV "\$V" || /late=0; : || /'
  mut next-dev-red-swallowed 's/^\[ "\$late" = 0 \] || die .*$/:/'
  mut next-dev-before-tag 's/^\$ARM "\$T" 120 || die/$NEXTDEV "$V"; &/'
  [ "$miss" = 0 ] && { echo "all mutants caught"; exit 0; }; exit 1
fi
[ -f "$SRC" ] || { echo "FAIL one_command.sh missing at $SRC"; exit 1; }
T=$(mktemp -d) || exit 2; trap 'rm -rf -- "${T:?}"' EXIT
BIN=$T/bin; mkdir -p "$BIN"
SHA=1111111111111111111111111111111111111111
BASE=2222222222222222222222222222222222222222   # the green nightly sha the release is handed (T5)
mkstub() { printf '#!/usr/bin/env bash\necho "%s $*" >> "$CALLS"\n%s\n' "$1" "$2" > "$BIN/$1"; chmod +x "$BIN/$1"; }
fails=0
row() { # name want_rc want_calls_regex forbid_calls_regex dry cr_conclusion cr_sha
  local name=$1 wrc=$2 want=$3 forbid=$4 dry=$5 concl=$6 crsha=$7
  export CALLS=$T/calls; : > "$CALLS"
  mkstub git 'case "$1" in rev-parse) case "$2" in *^) echo "${PARENT_SHA:-'"$BASE"'}" ;; *) echo '"$SHA"' ;; esac ;; diff) [ "$2" = "--no-renames" ] || exit 2; printf "%b\n" "${BUMP_FILES:-Cargo.toml}" ;; merge-base) [ -z "${NOTMAIN:-}" ] || exit 1 ;; esac; exit 0'
  mkstub nextdev '[ -z "${NEXTDEV_FAIL:-}" ] || exit 1; exit 0'
  mkstub bump 'exit 0'
  mkstub crux '[ -z "${CRUX_FAIL:-}" ] || exit 1; exit 0'
  mkstub shachecks 'if [ "$1" = --full ]; then [ -z "${FULLRUN_FAILS:-}" ] || exit "$FULLRUN_FAILS"; [ -z "${FULLRUN_GOES_RED:-}" ] || [ "$(grep -c "^shachecks --full" "$CALLS")" -lt 2 ] || exit 1; exit 0; fi;[ "${SHA_CHECKS_EVENT:-}" = "push" ] || exit 2; [ -z "${SHACHECKS_FAIL:-}" ] || exit 1; exit 0'
  mkstub publish 'echo "publish_env crux=${MODEL_LADDER_CRUX_DIR:-} cert=${CRUX_CERT:-}" >> "$CALLS"; exit 0'
  mkstub gh 'case "$*" in *"run list"*"--status success"*) [ -z "${NO_PRIOR_CLEANROOM:-}" ] && echo 42 || true;; *"run list"*) echo 42;; *"--log"*) [ -z "${DECOY:-}" ] || echo "2026-11-05T00:00:00Z   claim step summary carries \"tested-sha: <40hex>\""; echo "2026-11-05T00:00:01Z     tested-sha: '"$crsha"'";; *"run view"*) echo "'"$concl"'";; esac; exit 0'
  mkdir -p "$T/tmp"
  local a=(0.73.0 "$dry"); [ -n "${NOBASE:-}" ] || a+=("${BASEARG:-$BASE}")
  PATH=$BIN:$PATH ONE_CMD_BUMP=bump ONE_CMD_PUBLISH=publish ONE_CMD_NEXTDEV=nextdev ONE_CMD_CRUX=crux ONE_CMD_SHACHECKS="${ONE_CMD_SHACHECKS:-shachecks}" ONE_CMD_TMP="$T/tmp" ONE_CMD_POLL=0 ONE_CMD_ARM=true bash "$SRC" "${a[@]}" > "$T/out" 2>&1
  local rc=$?; [ -n "${DBG:-}" ] && cat "$T/out"
  [ -z "$(ls -A "$T/tmp")" ] || { echo "FAIL $name: scratch dir left behind"; fails=$((fails+1)); return; }
  [ "$rc" = "$wrc" ] || { echo "FAIL $name: rc=$rc want $wrc"; fails=$((fails+1)); return; }
  [ -z "$want" ] || grep -Eq -- "$want" "$CALLS" || { echo "FAIL $name: no call /$want/"; fails=$((fails+1)); return; }
  [ -z "$forbid" ] || ! grep -Eq -- "$forbid" "$CALLS" || { echo "FAIL $name: forbidden call /$forbid/"; fails=$((fails+1)); return; }
  echo "ok   $name"
}
row green-tags-then-publishes  0 '^git tag .*v0\.73\.0 '$SHA 'ZZZ'          0 success $SHA
row reuse-cleanroom-skips-dispatch 0 '^git tag .*v0\.73\.0 '$SHA '^gh workflow run ' 0 success $SHA
NO_PRIOR_CLEANROOM=1 row dispatch-passes-target-sha-and-mode 0 '^gh workflow run clean-room\.yml .* -f repos=aprender -f ref='$SHA' -f target_sha='$SHA' -f mode=cpu$' 'ZZZ' 0 success $SHA
row dry-run-never-tags         0 '^bump'                      '^(git tag|publish|nextdev)' 1 success $SHA
row red-cleanroom-no-tag       1 ''                           '^(git tag|publish|nextdev)' 0 failure $SHA
# T5 (APR-RELEASE-TRAIN): the release branch starts at the green nightly sha, never main HEAD
row builds-from-nightly-sha    0 '^git checkout -q -b release/0\.73\.0 '$BASE'$' 'ZZZ'  0 success $SHA
NOBASE=1 row no-sha-never-builds 2 ''                         '^(git checkout|bump|git tag|publish|nextdev)' 0 success $SHA
BASEARG=main row branch-name-is-not-a-sha 2 ''                '^(git checkout|bump|git tag|publish|nextdev)' 0 success $SHA
NOTMAIN=1 row sha-off-main-stops 1 ''                         '^(git checkout|bump|git tag|publish|nextdev)' 0 success $SHA
# T5: the next-dev bump opens the moment the tag is pushed; a failure there does not stop publish, but the run is red
row green-opens-next-dev       0 '^nextdev 0\.73\.0$'         'ZZZ'                0 success $SHA
tag_at=$(grep -nE '^git push origin v0\.73\.0$' "$CALLS" | cut -d: -f1); dev_at=$(grep -nE '^nextdev ' "$CALLS" | cut -d: -f1)
if [ -n "$tag_at" ] && [ -n "$dev_at" ] && [ "$dev_at" -gt "$tag_at" ]; then echo "ok   next-dev-after-tag-push"
else echo "FAIL next-dev-after-tag-push: tag push line ${tag_at:-none}, nextdev line ${dev_at:-none}"; fails=$((fails+1)); fi
NEXTDEV_FAIL=1 row next-dev-red-still-publishes 1 '^publish' 'ZZZ'                 0 success $SHA
DECOY=1 row decoy-line-first-still-tags 0 '^git tag .*v0\.73\.0 '$SHA 'ZZZ' 0 success $SHA
row wrong-sha-no-tag           1 ''                           '^(git tag|publish)' 0 success deadbeef
row absent-verdict-no-tag      1 ''                           '^(git tag|publish)' 0 "" ""
CRUX_FAIL=1 row red-crux-no-tag 1 '^crux --version 0\.73\.0 --sha '$SHA' ' '^(git tag|publish|nextdev)' 0 success $SHA
SHACHECKS_FAIL=1 row red-workspace-test-no-tag 1 '^shachecks '$BASE' CI:workspace-test$' '^(git tag|publish|nextdev)' 0 success $SHA
PARENT_SHA=3333333333333333333333333333333333333333 row wrong-parent-no-tag 1 '' '^(git tag|publish|nextdev)' 0 success $SHA
BUMP_FILES="crates/aprender-core/src/lib.rs" row non-version-file-no-tag 1 '' '^(git tag|publish|nextdev)' 0 success $SHA
BUMP_FILES="CHANGELOG.md\nCargo.lock\nCargo.toml\ncrates/aprender-data/README.md\ncrates/facades/provable-contracts/Cargo.toml\ncrates/facades/Cargo.lock\ndocs/roadmaps/roadmap.yaml" row bump-9059a10b0f-shape-allowed 0 '^git tag .*v0\.73\.0 '$SHA 'ZZZ' 0 success $SHA
BUMP_FILES="crates/facades/Cargo.toml" row facades-root-cargo-refused 1 '' '^(git tag|publish|nextdev)' 0 success $SHA
BUMP_FILES="crates/aprender-serve/tests/fixtures/wasm32-engine/Cargo.lock" row wasm32-fixture-lock-allowed 0 '^git tag .*v0\.73\.0 '$SHA 'ZZZ' 0 success $SHA
# The tag commit itself needs a full run, whatever BASE has; the refusal says what to release instead.
FULLRUN_FAILS=1 row no-full-run-on-the-tag-commit-no-tag 1 '^shachecks --full '$SHA'$' '^(git tag|publish|nextdev)' 0 success $SHA
if grep -q 'release from main with: bash scripts/release/prepare_bump.sh 0.73.0' "$T/out"; then echo "ok   refusal-names-a-command-that-works"
else echo "FAIL refusal-names-a-command-that-works: $(tail -n 1 "$T/out")"; fails=$((fails+1)); fi
FULLRUN_FAILS=4 row a-failed-read-is-said-to-be-one 1 '^shachecks --full '$SHA'$' '^(git tag|publish|nextdev)' 0 success $SHA
if grep -q 'could not be read' "$T/out"; then echo "ok   refusal-says-the-read-failed"
else echo "FAIL refusal-says-the-read-failed: $(tail -n 1 "$T/out")"; fails=$((fails+1)); fi
# That refusal comes before the push, the clean-room run and the CRUX wait; the question is asked again before the tag.
FULLRUN_FAILS=1 row no-full-run-stops-before-the-long-checks 1 '^shachecks --full '$SHA'$' '^(git push|gh |crux)' 0 success $SHA
FULLRUN_GOES_RED=1 row full-run-gone-red-during-the-checks-no-tag 1 '^crux ' '^(git tag|publish|nextdev)' 0 success $SHA
row asks-only-about-the-tag-commit 0 '^shachecks --full '$SHA'$' '^shachecks --full '$BASE'$' 0 success $SHA
# release.sh and stack_release.sh tag a commit they make themselves, so they stop before any git or cargo call.
hand() { # name script argument
  local d=$T/hand rc; rm -rf -- "${d:?}"; mkdir -p "$d/scripts" "$d/crate"
  printf 'version = "0.1.0"\n' > "$d/Cargo.toml"; cp "$d/Cargo.toml" "$d/crate/"
  printf '#!/usr/bin/env bash\nexit 0\n' > "$d/scripts/ci.sh"; chmod +x "$d/scripts/ci.sh"
  export CALLS=$T/calls; : > "$CALLS"; mkstub git 'exit 0'; mkstub cargo 'exit 0'
  (cd "$d" && PATH=$BIN:$PATH bash "$2" "$3") > "$T/out" 2>&1; rc=$?
  if [ "$rc" = 1 ] && [ ! -s "$CALLS" ] && grep -q 'release from main with: bash scripts/release/prepare_bump.sh' "$T/out"; then echo "ok   $1"
  else echo "FAIL $1: rc=$rc calls=$(tr '\n' '|' < "$CALLS")"; fails=$((fails+1)); fi
}
hand release-sh-stops-before-any-work "${RELEASE_SRC:-$HERE/../release.sh}" 9.9.9
hand stack-release-sh-stops-before-any-work "${STACK_SRC:-$HERE/../stack_release.sh}" crate
# D-02 real sha_checks.sh (non-stubbed): push SUCCESS on BASE tags; pull_request-only on BASE refuses. --full reads
# the stand-in gh, which holds a full run for the commit named and for no other.
export GH="$HERE/fake_gh_full_run.sh"
printf '%s\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-10-06T10:00:00Z\tpush\n' "$BASE" > "$T/push.tsv"
export FAKE_FULL_RUN="@sha=$SHA;schedule"
ONE_CMD_SHACHECKS="bash $HERE/sha_checks.sh" SHA_CHECKS_TSV="$T/push.tsv" row real-shachecks-base-push-tags 0 '^git tag .*v0\.73\.0 '$SHA 'ZZZ' 0 success $SHA
printf '%s\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-10-06T10:00:00Z\tpull_request\n' "$BASE" > "$T/pr.tsv"
ONE_CMD_SHACHECKS="bash $HERE/sha_checks.sh" SHA_CHECKS_TSV="$T/pr.tsv" row real-shachecks-base-pr-refuses 1 '' '^(git tag|publish|nextdev)' 0 success $SHA
FAKE_FULL_RUN="@sha=$SHA;push" ONE_CMD_SHACHECKS="bash $HERE/sha_checks.sh" SHA_CHECKS_TSV="$T/push.tsv" row real-shachecks-quick-run-on-the-tag-commit-refuses 1 '' '^(git tag|publish|nextdev)' 0 success $SHA
FAKE_FULL_RUN="@sha=$BASE;schedule" ONE_CMD_SHACHECKS="bash $HERE/sha_checks.sh" SHA_CHECKS_TSV="$T/push.tsv" row real-shachecks-full-run-on-base-only-refuses 1 '' '^(git tag|publish|nextdev)' 0 success $SHA
row crux-env-handed-to-publish 0 '^publish_env crux=.*/models-crux/'$SHA' cert=.*/evidence/crux/0\.73\.0/prompt-certification\.json$' 'ZZZ' 0 success $SHA
crux_at=$(grep -nE '^crux ' "$CALLS" | cut -d: -f1); tag_at2=$(grep -nE '^git tag ' "$CALLS" | cut -d: -f1)
if [ -n "$crux_at" ] && [ -n "$tag_at2" ] && [ "$crux_at" -lt "$tag_at2" ]; then echo "ok   crux-before-tag"
else echo "FAIL crux-before-tag: crux line ${crux_at:-none}, tag line ${tag_at2:-none}"; fails=$((fails+1)); fi
[ "$fails" = 0 ] && { echo "all rows held"; exit 0; }
echo "$fails row(s) failed"; exit 1
