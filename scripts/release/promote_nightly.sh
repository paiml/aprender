#!/usr/bin/env bash
# promote_nightly.sh -- receipt-gated promote: verify a green nightly SHA, and with --execute tag it (N26, FLOW-008, PMAT-5306)
#
#   bash scripts/release/promote_nightly.sh --sha <40-hex> --receipts DIR [--tag vX.Y.Z] [--repo DIR] [--execute]
#
# DEFAULT IS A DRY RUN: every check runs, the decision and the exact tag commands are printed, nothing
# is tagged, armed or pushed. With --execute it does exactly what autopilot.sh cut_tag() does today
# (git tag -a, pre-push-tags.sh --arm-release 120, git push origin <tag>) and no more. It has no tagging
# logic of its own: the tag guard stays the one that already exists.
#
# THE CHECKS (each one marked `# CHK:<name>`; falsify_promote_nightly.sh --mutants drops each in turn
# and requires a case-table row to go red):
#   (head: --repo is a git checkout and --sha a commit in it; an early, readable refusal, not a mutant target)
#   onmain       --sha is an ancestor of origin/main (fetched now)
#   version      [workspace.package] version in Cargo.toml at --sha is a final X.Y.Z; the tag is v<that>;
#                --tag, if given, must equal it
#   tag_local / tag_origin
#                that tag exists neither locally nor on origin (never re-tag); an unreachable origin refuses
#   policy       the standing release policy covers that version (scripts/lib/release_policy.sh, the
#                same judgement as autopilot's ap_policy_applies). Not covered or unjudgeable: refuse.
#                The readiness path (policy 0) is not supported here.
#   cert         evidence/crux/<ver>/prompt-certification.json exists at --sha and parses
#   cleanroom, models, dryrun
#                DIR/<lane>.json is exactly ONE document {"lane","sha":"<--sha>","status":"green"} for
#                clean-room, models, publish-dry-run. Missing, unreadable, two documents, red,
#                not_measured, another lane or another sha: refuse. Absent is never green.
#   cleanroom_run  clean-room also carries run_id (numeric), job "clean-room (aprender)", conclusion
#                success, tested_shas exactly [<sha>] (autopilot cascade_cleanroom_at_tag's assertions)
#   models_go    models also carries go "MODELS GO (CRUX smoke) on lambda and gx10 at <sha9>:" (the string
#                cut_tag greps) and hosts [gx10, lambda]
#   worktree     every gate, the tag, the arm marker and the push run from a fresh detached worktree of --sha
#                (the checkout's HEAD, index flags, untracked and excluded files are never consulted)
#   nodup        no duplicate key in a receipt;  runid  clean-room run_id is a plain positive integer string
#   facade       root [package] version equals the workspace version (or version.workspace = true)
#   coverage     scripts/release/tag_coverage_gate.sh --resolve <sha> (the existing coverage path) exits 0
#   full_run     a green schedule or workflow_dispatch run of ci.yml on exactly <sha> (sha_checks.sh --full)
#
# AFTER the push (--execute): scripts/release/carry_milestone.sh moves the released milestone's open items to the next (warns, never undoes the tag).
# NEVER here: cargo build/test/publish, gh workflow/release, tag delete, force push. The crates.io
# publish stays the manual `make publish` of RP-001; the Binary Release dispatch stays a printed step.
#
# exit: 0 all checks passed (dry-run: would promote; --execute: tagged and pushed) · 1 refused · 2 usage
set -uo pipefail

PROG=promote_nightly
die() { printf '%s: REFUSE -- %s\n' "$PROG" "$*" >&2; exit 1; }
usage() { printf '%s: %s\nusage: promote_nightly.sh --sha <40-hex> --receipts DIR [--tag vX.Y.Z] [--repo DIR] [--execute]\n' "$PROG" "$*" >&2; exit 2; }

sha="" rdir="" want_tag="" repo="." execute=0
while [ $# -gt 0 ]; do
    case "$1" in
        --sha) [ $# -ge 2 ] || usage "--sha needs a value"; sha=$2; shift 2 ;;
        --receipts) [ $# -ge 2 ] || usage "--receipts needs a value"; rdir=$2; shift 2 ;;
        --tag) [ $# -ge 2 ] || usage "--tag needs a value"; want_tag=$2; shift 2 ;;
        --repo) [ $# -ge 2 ] || usage "--repo needs a value"; repo=$2; shift 2 ;;
        --execute) execute=1; shift ;;
        *) usage "unknown argument: $1" ;;
    esac
done
[ -n "$sha" ] || usage "--sha is required"
[ -n "$rdir" ] || usage "--receipts is required"
[[ $sha =~ ^[0-9a-f]{40}$ ]] || usage "--sha must be a full 40-character lowercase hex sha"
command -v jq > /dev/null 2>&1 || die "jq is not installed: no receipt can be read"
[ -d "$repo" ] || die "--repo $repo is not a directory"
G() { git -C "$repo" "$@"; }

# head: --repo is a git checkout and --sha is a commit in it. The checkout's own HEAD and working tree are NOT
# judged and NOT used: every gate runs from a fresh worktree of --sha (below), so assume-unchanged, skip-worktree,
# untracked and excluded files in the checkout cannot reach a gate.
check_head() {
    G rev-parse --git-dir > /dev/null 2>&1 || die "$repo is not a git checkout"
    [ "$(G cat-file -t "$sha" 2> /dev/null)" = commit ] || die "$sha is not a commit in $repo"
}
check_head # redundant with onmain for refusals (fetch / merge-base fail first), so deliberately unmarked

# onmain: --sha is on origin/main
check_onmain() {
    G fetch -q origin main 2> /dev/null || die "cannot fetch origin main: nothing is measured"
    G merge-base --is-ancestor "$sha" refs/remotes/origin/main 2> /dev/null || die "$sha is not on origin/main"
}
check_onmain # CHK:onmain

# worktree: a fresh detached worktree of exactly --sha, like cut_tag's release worktree. The policy library, the
# coverage gate, the tag and the arm marker (which lives in this work tree's git dir) all run here.
wt="$repo"
wt_tmp=""
cleanup() { [ -z "$wt_tmp" ] || { G worktree remove --force "$wt_tmp/wt" > /dev/null 2>&1; rm -rf -- "${wt_tmp:?}"; G worktree prune > /dev/null 2>&1; }; return 0; }
trap cleanup EXIT
make_worktree() {
    wt_tmp=$(mktemp -d) || die "cannot make a temp directory"
    G worktree add -q --detach "$wt_tmp/wt" "$sha" > /dev/null 2>&1 || die "cannot make a worktree of $sha"
    wt="$wt_tmp/wt"
    [ "$(git -C "$wt" rev-parse HEAD)" = "$sha" ] || die "the worktree is not at $sha"
}
make_worktree # CHK:worktree

# version: the workspace version at the SHA, and the tag it names
ver=$(G show "$sha:Cargo.toml" 2> /dev/null | awk '
    /^\[/ { s = ($0 ~ /^\[workspace\.package\][[:space:]]*$/) }
    s && /^version[[:space:]]*=/ { v = $0; sub(/^[^"]*"/, "", v); sub(/".*$/, "", v); print v; exit }')
[ -n "$ver" ] || die "no [workspace.package] version in Cargo.toml at $sha"
tag="v$ver"
check_version() {
    [[ $ver =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "workspace version '$ver' is not a final X.Y.Z (pre-releases are not promoted here)"
    [ -z "$want_tag" ] || [ "$want_tag" = "$tag" ] || die "--tag $want_tag does not match the workspace version tag $tag"
}
check_version # CHK:version

# facade: the root [package] version is the workspace version (literal or version.workspace = true)
check_facade() {
    local fv
    fv=$(G show "$sha:Cargo.toml" 2> /dev/null | awk '
        /^\[/ { s = ($0 ~ /^\[package\][[:space:]]*$/) }
        s && /^version\.workspace[[:space:]]*=[[:space:]]*true/ { print "WORKSPACE"; exit }
        s && /^version[[:space:]]*=/ { v = $0; sub(/^[^"]*"/, "", v); sub(/".*$/, "", v); print v; exit }')
    [ -n "$fv" ] || die "facade: the root [package] has no version at $sha"
    [ "$fv" = WORKSPACE ] || [ "$fv" = "$ver" ] || die "facade: the root [package] version $fv is not the workspace version $ver"
}
check_facade # CHK:facade

# never re-tag: absent locally and on origin
check_tag_local() {
    G rev-parse -q --verify "refs/tags/$tag" > /dev/null 2>&1 && die "tag $tag already exists locally"
    return 0
}
check_tag_local # CHK:tag_local
check_tag_origin() {
    local out
    out=$(G ls-remote origin "refs/tags/$tag" "refs/tags/$tag^{}" 2> /dev/null) || die "cannot read tags on origin: nothing is measured"
    [ -z "$out" ] || die "tag $tag already exists on origin"
}
check_tag_origin # CHK:tag_origin

# policy: the standing release policy covers this version (autopilot ap_policy_applies, from this commit's own library)
check_policy() {
    local pol
    pol=$(cd "$wt" && . scripts/lib/release_policy.sh || exit 2
        t=$(mktemp) || exit 2
        release_policy_ladder contracts/model-capability-ladder-v1.yaml "$ver" > "$t"; r=$?
        l=$(cat "$t"); rm -f "${t:?}"
        [ -z "$l" ] || [ "$l" = contracts/model-capability-ladder-v1.yaml ] || rm -f "${l:?}"
        [ "$r" = 0 ] || { printf '%s\n' "$RP_WHY" >&2; exit "$r"; }
        printf '%s\n' "$RP_APPLIES") || die "the standing release policy cannot be judged for $ver: nothing is measured"
    [ "$pol" = 1 ] || die "the standing release policy does not cover $ver (policy=$pol): the readiness path is not supported by this adapter"
}
check_policy # CHK:policy

# cert: the CRUX prompt certification is in the commit
check_cert() {
    local p="evidence/crux/$ver/prompt-certification.json"
    G cat-file -e "$sha:$p" 2> /dev/null || die "no $p at $sha"
    G show "$sha:$p" 2> /dev/null | jq -e . > /dev/null 2>&1 || die "$p at $sha is not valid JSON"
}
check_cert # CHK:cert

# receipts: {"lane","sha","status":"green"} for exactly this sha
[ -d "$rdir" ] || die "receipts directory '$rdir' does not exist"
# Every receipt is read with jq -s: exactly ONE JSON document, so a second document cannot hide behind the first.
# receipt_nodup FILE: no key may appear twice in the one document (jq keeps the last, which would hide a red).
# Flat receipts only: a key counts once per scalar value or once at its first array element.
receipt_nodup() {
    jq -n --stream -e '[inputs | select(length == 2) | .[0] | select(.[1:] | all(. == 0)) | .[0]] | length == (unique | length)' "$1" > /dev/null 2>&1 \
        || die "$1 has a duplicate key"
}
receipt() {
    local lane=$1 f="$rdir/$1.json"
    [ -s "$f" ] || die "$lane receipt missing: $f"
    receipt_nodup "$f" # CHK:nodup
    jq -s -e --arg l "$lane" --arg s "$sha" 'length == 1 and (.[0] | .lane == $l and .sha == $s and .status == "green")' "$f" > /dev/null 2>&1 \
        || die "$lane receipt $f is unreadable, not exactly one document, not for lane $lane, not bound to $sha, or not green"
}
# models: the same go-string autopilot cut_tag greps for, at this sha9, on both hosts
receipt_models_go() {
    jq -s -e --arg g "MODELS GO (CRUX smoke) on lambda and gx10 at ${sha:0:9}:" \
        'length == 1 and (.[0] | .go == $g and ((.hosts // []) | sort) == ["gx10", "lambda"])' "$rdir/models.json" > /dev/null 2>&1 \
        || die "models receipt does not carry 'MODELS GO (CRUX smoke) on lambda and gx10 at ${sha:0:9}:' with hosts gx10 and lambda"
}
# clean-room: what autopilot cascade_cleanroom_at_tag asserts: a run id, job 'clean-room (aprender)' concluded success,
# and the tested-sha lines of that job are exactly the one sha
# run_id: a plain positive decimal integer in a string (no 4.2e1, no 042, no trailing newline)
receipt_runid() {
    jq -s -e 'length == 1 and (.[0].run_id | type == "string" and test("\\A[1-9][0-9]*\\z"))' "$rdir/clean-room.json" > /dev/null 2>&1 \
        || die "clean-room receipt run_id is not a plain positive integer string"
}
receipt_cleanroom_run() {
    jq -s -e --arg s "$sha" \
        'length == 1 and (.[0] | .job == "clean-room (aprender)" and .conclusion == "success" and .tested_shas == [$s])' \
        "$rdir/clean-room.json" > /dev/null 2>&1 \
        || die "clean-room receipt lacks a numeric run_id, job 'clean-room (aprender)' with conclusion success, or tested_shas exactly [$sha]"
}
receipt clean-room # CHK:cleanroom
receipt_runid # CHK:runid
receipt_cleanroom_run # CHK:cleanroom_run
receipt models # CHK:models
receipt_models_go # CHK:models_go
receipt publish-dry-run # CHK:dryrun

# coverage: the existing path (coverage-nightly's receipt, judged by tag_coverage_gate.sh) before the tag
check_coverage() {
    local cov="$wt/scripts/release/tag_coverage_gate.sh" o
    [ -f "$cov" ] || die "coverage: $cov is missing at $sha"
    o=$(cd "$wt" && bash scripts/release/tag_coverage_gate.sh --resolve "$sha" 2>&1) || die "coverage gate refused: $(printf '%s' "$o" | tail -n 2 | tr '\n' ' ')"
}
check_coverage # CHK:coverage

# D-02 (#8467): refuse to promote/tag a commit without a green push-run CI:workspace-test.
# Always run this HEAD checkout's sha_checks.sh (never the candidate worktree's copy, which may predate event=push).
check_workspace_test() {
    local sc o
    sc="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/sha_checks.sh"
    [ -f "$sc" ] || die "D-02: $sc is missing"
    o=$(SHA_CHECKS_EVENT=push bash "$sc" "$sha" "CI:workspace-test" 2>&1) \
        || die "D-02: commit $sha has no green CI:workspace-test push run: $(printf '%s' "$o" | tail -n 2 | tr '\n' ' ')"
}
check_workspace_test # CHK:workspace_test

# A push run is the quick test tier only: the tag also needs a green FULL run of ci.yml on exactly this commit.
check_full_run() {
    local o
    o=$(bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/sha_checks.sh" --full "$sha" 2>&1) \
        || die "D-02: commit $sha has no green full CI run: $(printf '%s' "$o" | tail -n 1)"
}
check_full_run # CHK:full_run

arm="bash scripts/hooks/pre-push-tags.sh --arm-release $tag 120"
printf '%s: DECISION: PROMOTE %s at %s (%s)\n' "$PROG" "$tag" "$sha" "$([ "$execute" = 1 ] && echo execute || echo dry-run)"
printf '  git tag -a %s -m "aprender %s" %s\n  %s\n  git push origin %s\n' "$tag" "$tag" "$sha" "$arm" "$tag"

if [ "$execute" != 1 ]; then
    printf '%s: dry-run: nothing tagged, armed or pushed. Re-run with --execute to perform the above.\n' "$PROG"
    exit 0
fi

# exactly cut_tag's tail: tag, arm the pre-push tag guard for 120 s, push
git -C "$wt" tag -a "$tag" -m "aprender $tag" "$sha" || die "git tag failed"
(cd "$wt" && $arm) || die "arming $tag for the pre-push tag guard failed -- tag NOT pushed (the local tag $tag stays; a human decides)"
git -C "$wt" -c push.followTags=false push --no-follow-tags origin "refs/tags/$tag:refs/tags/$tag" || die "tag push failed ($tag exists locally, not on origin)"

# milestones are labels, not gates (operator 2026-11-03): carry the released milestone's open items to the next.
# A failure here warns and never undoes the tag.
if [ -f "$wt/scripts/release/carry_milestone.sh" ]; then
    bash "$wt/scripts/release/carry_milestone.sh" "${tag#v}" --execute || printf '%s: WARN milestone carry for %s failed -- tag stands; re-run carry_milestone.sh %s --execute\n' "$PROG" "$tag" "${tag#v}" >&2
else
    printf '%s: WARN carry_milestone.sh absent at %s -- open items stay in milestone %s\n' "$PROG" "$sha" "${tag#v}" >&2
fi

printf '%s: TAGGED and pushed %s at %s. Next, by hand:\n' "$PROG" "$tag" "$sha"
printf '  1. gh release create %s --verify-tag --draft ...   (then Binary Release)\n' "$tag"
printf '  2. gh workflow run binary-release.yml --ref %s -f tag=%s   (Binary Release dispatch)\n' "$tag" "$tag"
printf '  3. crates.io publish stays manual: `make publish` per RP-001 (ask before the cascade)\n'
exit 0
