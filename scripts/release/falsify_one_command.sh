#!/usr/bin/env bash
# falsify_one_command.sh -- case table for scripts/release/one_command.sh (KZ-001 b, aprender#6729)
#   bash scripts/release/falsify_one_command.sh     # exit 0 = every row held
# one_command.sh runs: bump -> clean-room on the bump sha -> tag -> publish. All of git, gh, bump and
# publish are stubs on PATH that append their argv to $CALLS; nothing real is touched.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 2
SRC="${ONE_CMD_SRC:-$HERE/one_command.sh}"; unset TRAIN_FAIL CRUX_FAIL SHACHECKS_FAIL NEXTDEV_FAIL NOTMAIN NOBASE BASEARG PARENT_SHA BUMP_FILES DECOY SHA_CHECKS_TSV SHA_CHECKS_EVENT SHA_CHECKS_REPO DBG ONE_CMD_TRIES ONE_CMD_SHACHECKS ONE_CMD_INFRA ONE_CMD_SRC GIT_INDEX_FILE GIT_CONFIG_GLOBAL GIT_CONFIG_SYSTEM GIT_CONFIG_COUNT GIT_NAMESPACE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_CEILING_DIRECTORIES
if [ "${1:-}" = --mutants ]; then
  M=$(mktemp -d) || exit 2; trap 'rm -rf -- "${M:?}"' EXIT; miss=0; TRAIN_FAIL=1 ONE_CMD_TRIES=0 SHA_CHECKS_EVENT=push ONE_CMD_INFRA=x GIT_INDEX_FILE=/nonexistent GIT_CONFIG_GLOBAL=/nonexistent GIT_CONFIG_COUNT=1 bash "$0" --no-mutants >/dev/null || { echo "FAIL unmutated baseline"; exit 1; }
  mut() { sed "$2" "$HERE/one_command.sh" > "$M/m.sh"; cmp -s "$HERE/one_command.sh" "$M/m.sh" && { echo "MUTANT $1 did not apply"; miss=$((miss+1)); return; }
    ONE_CMD_SRC="$M/m.sh" bash "$0" --no-train-selftest > /dev/null 2>&1 && { echo "MUTANT $1 SURVIVED"; miss=$((miss+1)); }; }
  mut sha-check-dropped 's/^\[ "\$tested" = "\$SHA" \] .*$/:/'
  mut first-match-unanchored "s/^tested=.*\$/tested=\$(gh run view \"\$id\" --repo \"\$INFRA\" --log | sed -n 's\/.*tested-sha: *\/\/p' | head -1)/"
  mut success-check-dropped 's/^\[ "\$c" = success \] .*$/:/'
  mut dry-run-ignored 's/^if \[ "\$DRY" = 1 \]; then$/if false; then/'
  mut tag-before-verdict 's/^git push -q origin "\$BR".*$/git tag -a "$T" -m x "$SHA"/'
  mut crux-check-dropped 's/^\$CRUX --version.*$/:/'
  mut shachecks-dropped 's/^SHA_CHECKS_EVENT=push \$SHACHECKS .*$/:/'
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
  mut train-check-dropped 's/^env -u RELEASE_TRAIN_ROOT .*$/:/'
  mut train-env-unstripped 's/^env -u RELEASE_TRAIN_ROOT -u RELEASE_TRAIN_REPO -u RELEASE_TRAIN_DEMOS_REPO -u GIT_DIR -u GIT_WORK_TREE //'; mut train-env-root 's/ -u RELEASE_TRAIN_ROOT//'; mut train-env-repo 's/ -u RELEASE_TRAIN_REPO//'; mut train-env-demos 's/ -u RELEASE_TRAIN_DEMOS_REPO//'; mut train-env-gitdir 's/ -u GIT_DIR//'; mut train-env-gitwt 's/ -u GIT_WORK_TREE//'
  mut next-dev-skipped 's/^late=0; \$NEXTDEV "\$V" || /late=0; : || /'
  mut next-dev-red-swallowed 's/^\[ "\$late" = 0 \] || die .*$/:/'
  mut next-dev-before-tag 's/^\$ARM "\$T" 120 || die/$NEXTDEV "$V"; &/'
  mkdir -p "$M/release"; cp "$HERE/hw_matrix_parity_verify.sh" "$M/release/hw_matrix_parity_verify.sh"; mut_st() { local o; sed "$3" "$2" > "$M/s.sh"; cmp -s "$2" "$M/s.sh" && { echo "MUTANT $1 did not apply"; miss=$((miss+1)); return; }; o=$(bash "$M/s.sh" --self-test 2>&1) && { echo "MUTANT $1 SURVIVED"; miss=$((miss+1)); return; }; [[ $o == *"SELF-TEST FAILED"* ]] || { echo "MUTANT $1 wrong err"; miss=$((miss+1)); }; }; mut_st train-fails-gate "$HERE/../release_train_check.sh" 's/fails=0 n=0/fails=1 n=0/'; mut_st train-count-gate "$HERE/../release_train_check.sh" 's/fails=0 n=0/fails=0 n=1/'; mut_st hw-fails-gate "$HERE/hw_matrix_parity_verify.sh" 's/fails=0 n=0/fails=1 n=0/'; mut_st hw-count-gate "$HERE/hw_matrix_parity_verify.sh" 's/fails=0 n=0/fails=0 n=1/'; [ "$miss" = 0 ] && { echo "all mutants caught"; exit 0; }; exit 1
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
  mkstub shachecks '[ "${SHA_CHECKS_EVENT:-}" = "push" ] || exit 2; [ -z "${SHACHECKS_FAIL:-}" ] || exit 1; exit 0'
  mkstub train '[ -z "${RELEASE_TRAIN_REPO:-}${RELEASE_TRAIN_ROOT:-}${RELEASE_TRAIN_DEMOS_REPO:-}${GIT_DIR:-}${GIT_WORK_TREE:-}" ] || exit 3; [ -z "${TRAIN_FAIL:-}" ] || exit 1; exit 0'
  mkstub publish 'echo "publish_env crux=${MODEL_LADDER_CRUX_DIR:-} cert=${CRUX_CERT:-}" >> "$CALLS"; exit 0'
  mkstub gh 'case "$*" in *"run list"*) echo 42;; *"--log"*) [ -z "${DECOY:-}" ] || echo "2026-11-05T00:00:00Z   claim step summary carries \"tested-sha: <40hex>\""; echo "2026-11-05T00:00:01Z     tested-sha: '"$crsha"'";; *"run view"*) echo "'"$concl"'";; esac; exit 0'
  mkdir -p "$T/tmp" "$T/s/release"; cp "$SRC" "$T/s/release/one_command.sh"; cp "$BIN/train" "$T/s/release_train_check.sh"
  local a=(0.73.0 "$dry"); [ -n "${NOBASE:-}" ] || a+=("${BASEARG:-$BASE}")
  PATH=$BIN:$PATH RELEASE_TRAIN_ROOT=/evil RELEASE_TRAIN_REPO=evil/fork RELEASE_TRAIN_DEMOS_REPO=evil/demos GIT_DIR=/evil/.git GIT_WORK_TREE=/evil ONE_CMD_BUMP=bump ONE_CMD_PUBLISH=publish ONE_CMD_NEXTDEV=nextdev ONE_CMD_CRUX=crux ONE_CMD_SHACHECKS="${ONE_CMD_SHACHECKS:-shachecks}" ONE_CMD_TMP="$T/tmp" ONE_CMD_POLL=0 ONE_CMD_ARM=true bash "$T/s/release/one_command.sh" "${a[@]}" > "$T/out" 2>&1
  local rc=$?; [ -n "${DBG:-}" ] && cat "$T/out"
  [ -z "$(ls -A "$T/tmp")" ] || { echo "FAIL $name: scratch dir left behind"; fails=$((fails+1)); return; }
  [ "$rc" = "$wrc" ] || { echo "FAIL $name: rc=$rc want $wrc"; fails=$((fails+1)); return; }
  [ -z "$want" ] || grep -Eq -- "$want" "$CALLS" || { echo "FAIL $name: no call /$want/"; fails=$((fails+1)); return; }
  [ -z "$forbid" ] || ! grep -Eq -- "$forbid" "$CALLS" || { echo "FAIL $name: forbidden call /$forbid/"; fails=$((fails+1)); return; }
  echo "ok   $name"
}
row green-tags-then-publishes  0 '^git tag .*v0\.73\.0 '$SHA 'ZZZ'          0 success $SHA
row dry-run-never-tags         0 '^bump'                      '^(git tag|publish|nextdev)' 1 success $SHA
row red-cleanroom-no-tag       1 ''                           '^(git tag|publish|nextdev)' 0 failure $SHA
# T5 (APR-RELEASE-TRAIN): the release branch starts at the green nightly sha, never main HEAD
row builds-from-nightly-sha    0 '^git checkout -q -b release/0\.73\.0 '$BASE'$' 'ZZZ'  0 success $SHA
NOBASE=1 row no-sha-never-builds 2 ''                         '^(git checkout|bump|git tag|publish|nextdev)' 0 success $SHA
BASEARG=main row branch-name-is-not-a-sha 2 ''                '^(git checkout|bump|git tag|publish|nextdev)' 0 success $SHA
NOTMAIN=1 row sha-off-main-stops 1 ''                         '^(git checkout|bump|git tag|publish|nextdev)' 0 success $SHA
TRAIN_FAIL=1 row red-train-preflight-no-tag 1 '^train 0\.73\.0 '$BASE'$' '^(git checkout|bump|git tag|publish|nextdev)' 0 success $SHA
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
# D-02 real sha_checks.sh (non-stubbed): push SUCCESS on BASE tags; pull_request-only on BASE refuses.
printf '%s\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-10-06T10:00:00Z\tpush\n' "$BASE" > "$T/push.tsv"
ONE_CMD_SHACHECKS="bash $HERE/sha_checks.sh" SHA_CHECKS_TSV="$T/push.tsv" row real-shachecks-base-push-tags 0 '^git tag .*v0\.73\.0 '$SHA 'ZZZ' 0 success $SHA
printf '%s\tCI\tworkspace-test\tCOMPLETED\tSUCCESS\t2026-10-06T10:00:00Z\tpull_request\n' "$BASE" > "$T/pr.tsv"
ONE_CMD_SHACHECKS="bash $HERE/sha_checks.sh" SHA_CHECKS_TSV="$T/pr.tsv" row real-shachecks-base-pr-refuses 1 '' '^(git tag|publish|nextdev)' 0 success $SHA
row crux-env-handed-to-publish 0 '^publish_env crux=.*/models-crux/'$SHA' cert=.*/evidence/crux/0\.73\.0/prompt-certification\.json$' 'ZZZ' 0 success $SHA
crux_at=$(grep -nE '^crux ' "$CALLS" | cut -d: -f1); tag_at2=$(grep -nE '^git tag ' "$CALLS" | cut -d: -f1)
if [ -n "$crux_at" ] && [ -n "$tag_at2" ] && [ "$crux_at" -lt "$tag_at2" ]; then echo "ok   crux-before-tag"
else echo "FAIL crux-before-tag: crux line ${crux_at:-none}, tag line ${tag_at2:-none}"; fails=$((fails+1)); fi
[ "${1:-}" = "--no-train-selftest" ] || RELEASE_TRAIN_ROOT=/evil RELEASE_TRAIN_REPO=evil/fork RELEASE_TRAIN_DEMOS_REPO=evil/demos GIT_DIR=/nonexistent GIT_WORK_TREE=/nonexistent GIT_INDEX_FILE=/nonexistent GIT_CONFIG_GLOBAL=/nonexistent GIT_CONFIG_COUNT=1 bash "$HERE/../release_train_check.sh" --self-test >/dev/null || { echo "FAIL release_train_check --self-test"; fails=$((fails+1)); }; [ -n "${1:-}" ] || bash "$0" --mutants >/dev/null || { echo "FAIL falsify_one_command --mutants"; fails=$((fails+1)); }; [ "$fails" = 0 ] && { echo "all rows held"; exit 0; }
echo "$fails row(s) failed"; exit 1
