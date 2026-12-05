#!/usr/bin/env bash
# falsify_build_prerelease.sh -- case table for build_prerelease.sh (#7954, under master #7017).
#
#   bash scripts/release/falsify_build_prerelease.sh
#
# Each row runs the script with one input and checks the exit code and the output. A fake `gh` on PATH
# records any call: the script must plan and never act, so no row may leave a marker behind.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)" || exit 2
SCRIPT="$ROOT/scripts/release/build_prerelease.sh"
SHA=0123456789abcdef0123456789abcdef01234567
WORK="$(mktemp -d)" || exit 2
trap 'rm -rf -- "${WORK:?}"' EXIT
mkdir -p "$WORK/bin"
printf '#!/bin/sh\necho called >> "%s/gh-called"\nexit 0\n' "$WORK" >"$WORK/bin/gh"
chmod +x "$WORK/bin/gh"
: >"$WORK/tags-empty"
printf 'build-202612042012-0123456\nv0.1.0\n' >"$WORK/tags-hit"
export PATH="$WORK/bin:$PATH"

pass=0
fail=0
skip=0
out=""
rc=0

# run ARGS...: sets $out (stdout+stderr) and $rc
run() {
	out="$(bash "$SCRIPT" "$@" 2>&1)"
	rc=$?
}

# expect NAME WANT_RC: checks $rc against WANT_RC
expect_rc() {
	if [ "$rc" -eq "$2" ]; then
		pass=$((pass + 1))
	else
		fail=$((fail + 1))
		echo "FAIL $1: rc=$rc want=$2"
		echo "$out" | tail -n 5 | sed 's/^/    /'
	fi
}

# expect_has NAME NEEDLE: $out must contain the fixed string NEEDLE
expect_has() {
	if grep -qF -- "$2" <<<"$out"; then
		pass=$((pass + 1))
	else
		fail=$((fail + 1))
		echo "FAIL $1: output lacks [$2]"
	fi
}

# expect_lacks NAME NEEDLE: $out must not contain the fixed string NEEDLE
expect_lacks() {
	if grep -qF -- "$2" <<<"$out"; then
		fail=$((fail + 1))
		echo "FAIL $1: output has forbidden [$2]"
	else
		pass=$((pass + 1))
	fi
}

# 1. green main, fresh tag: plan emitted, dry-run, pre-release flag
run --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-empty" --now 202612042012
expect_rc green_new 0
expect_has green_new "build-202612042012-0123456"
expect_has green_new "--prerelease"
expect_has green_dry_run "DRY RUN"
expect_lacks green_no_delete "delete"
expect_lacks green_no_force "--force"
expect_lacks green_no_retag "tag -f"

# 2. --now is required: the planner reads no clock, so a missing stamp is a usage error and no plan
run --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-empty"
expect_rc missing_now 2
expect_has missing_now "--now"
expect_lacks missing_now_no_plan "gh release create"

# 3. a new minute gives a new tag even when an older build tag exists (never re-tag)
run --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-hit" --now 202612042013
expect_rc new_minute_tag 0
expect_has new_minute_tag "build-202612042013-0123456"

# 4. main not green: refuse, plan nothing
for state in failure in_progress not_measured ""; do
	run --sha "$SHA" --ci-state "$state" --remote-tags "$WORK/tags-empty" --now 202612042012
	expect_rc "ci_${state:-empty}" 3
	expect_lacks "ci_${state:-empty}_no_plan" "gh release create"
done

# 5. the tag already exists on the remote: refuse, never re-tag
run --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-hit" --now 202612042012
expect_rc tag_exists 4
expect_lacks tag_exists_no_plan "gh release create"

# 6. usage: missing CI state, malformed or short sha, unknown flag
run --sha "$SHA" --remote-tags "$WORK/tags-empty" --now 202612042012
expect_rc missing_ci_state 2
run --sha zzz --ci-state success --remote-tags "$WORK/tags-empty" --now 202612042012
expect_rc bad_sha 2
run --sha "${SHA:0:39}" --ci-state success --remote-tags "$WORK/tags-empty" --now 202612042012
expect_rc short_sha 2
run --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-empty" --now 202612042012 --bogus
expect_rc unknown_flag 2

# 6b. a value flag given last with no value must be a usage error, not a hang (timeout guards the row)
for flag in --sha --ci-state --remote-tags --now; do
	out="$(timeout 5 bash "$SCRIPT" --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-empty" --now 202612042012 "$flag" 2>&1)"
	rc=$?
	expect_rc "last_${flag#--}_no_value" 2
done

# 6c. the tag list must be a regular file: a directory is refused, never read as "no tags"
run --sha "$SHA" --ci-state success --remote-tags "$WORK" --now 202612042012
expect_rc remote_tags_dir 2
expect_lacks remote_tags_dir_no_plan "gh release create"

# 6d. a tag list that cannot be read is a read failure: exit 5, not usage. The path does not exist, so no uid
# can read it, root included. chmod-based fixtures are not used: root ignores mode bits, so they would skip.
# Line 50 of build_prerelease.sh is the check that exits 5 here; if it exits 2, this row goes red.
run --sha "$SHA" --ci-state success --remote-tags "$WORK/no-such-tags" --now 202612042012
expect_rc remote_tags_unreadable 5
expect_lacks remote_tags_unreadable_no_plan "gh release create"

# 6d2. a tag list with CRLF line endings still matches the tag: the planner must refuse the existing tag (exit 4)
printf 'v0.1.0\r\nbuild-202612042012-0123456\r\n' >"$WORK/tags-crlf"
run --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-crlf" --now 202612042012
expect_rc tag_exists_crlf 4
expect_lacks tag_exists_crlf_no_plan "gh release create"

# 6e. grep failing with status 2 (not "found" or "not found") must fail closed with exit 5.
# A fake grep is put on PATH for the script only, so the falsifier's own greps are unaffected.
mkdir -p "$WORK/bin-grep"
printf '#!/bin/sh\nexit 2\n' >"$WORK/bin-grep/grep"
chmod +x "$WORK/bin-grep/grep"
out="$(PATH="$WORK/bin-grep:$PATH" bash "$SCRIPT" --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-empty" --now 202612042012 2>&1)"
rc=$?
expect_rc grep_read_failure 5
expect_lacks grep_read_failure_no_plan "gh release create"

# 7a. no row may have called gh
if [ -e "$WORK/gh-called" ]; then
	fail=$((fail + 1))
	echo "FAIL no_gh_call: the script called gh"
else
	pass=$((pass + 1))
fi

# 7b. the check must be able to go red. The planner never calls gh by construction, so a copy of it with
# one gh call prepended is the mutant: the same marker must appear, or the check is blind.
{
	printf 'gh release list >/dev/null 2>&1 || true\n'
	cat "$SCRIPT"
} >"$WORK/mutant.sh"
bash "$WORK/mutant.sh" --sha "$SHA" --ci-state success --remote-tags "$WORK/tags-empty" --now 202612042012 >/dev/null 2>&1
if [ -e "$WORK/gh-called" ]; then
	pass=$((pass + 1))
	rm -f -- "$WORK/gh-called"
else
	fail=$((fail + 1))
	echo "FAIL no_gh_call_detector_blind: a script that calls gh was not caught"
fi

echo "build_prerelease falsifier: pass=$pass fail=$fail skip=$skip"
[ "$fail" -eq 0 ]
