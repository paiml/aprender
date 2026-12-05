#!/usr/bin/env bash
# build_prerelease.sh -- plan a build-* pre-release for one green main commit (#7954, master #7017).
#
#   bash scripts/release/build_prerelease.sh --sha <40-hex> --ci-state <state> --remote-tags FILE [--now YYYYMMDDHHMM]
#
# A pure decision. It reads its inputs and prints a plan; it never calls gh or git, never creates,
# deletes or re-tags a release, and never pushes. The caller (forjar, later) reads `ci / gate` on main
# and lists the remote tags, then passes the results in.
#
#   --sha          the commit to pre-release (40 lowercase hex)
#   --ci-state     the state of `ci / gate` on that commit; only `success` proceeds
#   --remote-tags  a file with one tag name per line, as read from the remote
#   --now          UTC minute stamp for the tag, YYYYMMDDHHMM (required: the caller supplies the clock)
#
# Tag: build-<YYYYMMDDHHMM>-<sha7>. One tag per batch: a new minute is a new tag. Tags are never moved.
#
# Exit codes: 0 plan printed, 2 usage, 3 CI not green (no plan), 4 tag already on the remote (no plan),
# 5 remote tag list unreadable (no plan).
set -uo pipefail

die() {
	echo "build_prerelease: $1" >&2
	exit "$2"
}

sha=""
ci_state="__unset__"
remote_tags=""
now=""
while [ "$#" -gt 0 ]; do
	case "$1" in
	--sha | --ci-state | --remote-tags | --now)
		[ "$#" -ge 2 ] || die "$1 needs a value" 2
		case "$1" in
		--sha) sha="$2" ;;
		--ci-state) ci_state="$2" ;;
		--remote-tags) remote_tags="$2" ;;
		--now) now="$2" ;;
		esac
		shift 2
		;;
	*) die "unknown argument: $1" 2 ;;
	esac
done

[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || die "--sha must be 40 lowercase hex characters" 2
[ "$ci_state" != "__unset__" ] || die "--ci-state is required" 2
[ -n "$remote_tags" ] || die "--remote-tags FILE is required" 2
[ ! -e "$remote_tags" ] || [ -f "$remote_tags" ] || die "--remote-tags: not a regular file: $remote_tags" 2 # missing: line 50 (exit 5)
[ -r "$remote_tags" ] || die "--remote-tags: cannot read $remote_tags" 5
[ -n "$now" ] || die "--now YYYYMMDDHHMM is required (the planner reads no clock)" 2
[[ "$now" =~ ^[0-9]{12}$ ]] || die "--now must be YYYYMMDDHHMM" 2

if [ "$ci_state" != "success" ]; then
	die "refused: ci / gate on $sha is '$ci_state', not success; main is not green" 3
fi

tag="build-${now}-${sha:0:7}"
# CRLF line endings are stripped so a tag list written on another platform still matches.
tags="$(tr -d '\r' <"$remote_tags")" || die "refused: cannot read the remote tag list $remote_tags" 5
# grep: 0 = found (refuse), 1 = not found (proceed). Any other status is a read failure: fail closed.
grep_status=0
grep -qxF -- "$tag" <<<"$tags" || grep_status=$?
if [ "$grep_status" -eq 0 ]; then
	die "refused: tag $tag already exists on the remote; tags are never re-tagged" 4
elif [ "$grep_status" -ne 1 ]; then
	die "refused: cannot read the remote tag list $remote_tags (grep status $grep_status)" 5
fi

echo "build_prerelease plan (DRY RUN: nothing is created)"
echo "  sha:    $sha"
echo "  tag:    $tag"
echo "  create: gh release create $tag --prerelease --target $sha --title $tag --notes-file -"
