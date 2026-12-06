#!/bin/sh
# ORDER 146: fixture test for check-pr-runner-labels.sh. Planted defects must turn the guard red; the good
# fixture and the real workflows must pass. Usage: check-pr-runner-labels-test.sh
set -eu

here=$(cd "$(dirname "$0")" && pwd)
guard="$here/check-pr-runner-labels.sh"
fx="$here/tests/runner-labels"
fail=0

# Build the judge once; every guard call below runs the prebuilt binary, not cargo (ORDER 146 CI cost).
if [ -z "${PR_RUNNER_LABELS_BIN:-}" ]; then
    if ! PR_RUNNER_LABELS_BIN=$(sh "$guard" --bin-path); then
        echo "FAIL  judge binary did not build"
        exit 1
    fi
    export PR_RUNNER_LABELS_BIN
fi

expect_pass() {
    if sh "$guard" "$2" >/dev/null 2>&1; then
        echo "ok    pass: $1"
    else
        echo "FAIL  expected pass: $1"
        fail=1
    fi
}

# Red means exit nonzero AND a FAIL line: a missing fixture or a crash is not a planted-defect catch.
expect_red() {
    # A missing fixture also makes the guard print FAIL and exit 1; that is not a catch.
    if [ ! -d "$2" ]; then
        echo "FAIL  fixture missing: $2 ($1)"
        fail=1
        return
    fi
    rc=0
    out=$(sh "$guard" "$2" 2>&1) || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "FAIL  expected red: $1"
        fail=1
    elif printf '%s\n' "$out" | grep -q '^FAIL '; then
        echo "ok    red: $1"
    else
        echo "FAIL  red without a FAIL line (rc=$rc): $1"
        fail=1
    fi
}

expect_pass "good fixture (mixed expression, list runs_on, intel exempt, release on clean-room)" "$fx/good"
expect_red "mixed push/PR job left on clean-room" "$fx/bad-mixed"
expect_red "list-form on: with pull_request job on clean-room" "$fx/bad-list-on"
expect_red "flow-map on: {pull_request: {}} with a clean-room job" "$fx/bad-flowmap-on"
expect_red "quoted \"on\": key with a clean-room PR job" "$fx/bad-quoted-on"
expect_red "single-quoted 'on': key with a clean-room PR job" "$fx/bad-single-quoted-on"
expect_red "flow list on the line after on: with a clean-room PR job" "$fx/bad-flow-next-line"
expect_red "unparseable on: trigger (fail closed)" "$fx/bad-unparseable-on"
expect_red "pull_request_target on clean-room" "$fx/bad-pull-request-target"
expect_red "reusable caller runs_on clean-room on pull_request" "$fx/bad-reusable"
expect_red "reusable caller with an unconditional literal tier2 runs_on (push to main scans tier2)" "$fx/bad-reusable-unconditional"
expect_red "release job moved off clean-room" "$fx/bad-release"
expect_red "release-triggered job with an unmatched name on a literal tier2 label" "$fx/bad-release-unnamed"
expect_red "release-named job on a pull_request workflow on a tier2 label (allowlist not gated on pr)" "$fx/bad-release-named-job-on-pr"
expect_red "substring release keyword in job id (cratepublish) on tier2 (fail closed)" "$fx/bad-release-substring-cratepublish"
expect_red "substring release keyword in job id (codesign) on tier2 (fail closed)" "$fx/bad-release-substring-codesign"
expect_red "substring release keyword in job id (prerelease-notes) on tier2 (fail closed)" "$fx/bad-release-substring-prerelease-notes"
expect_red "job key with a space before the colon (publish :) escapes to the previous job" "$fx/bad-release-spaced-colon"
expect_red "push-only if with an || draft tail still runs on pull_request" "$fx/bad-pushonly-or-draft"
expect_red "push-only if with an || always() tail still runs on pull_request" "$fx/bad-pushonly-or-always"
expect_red "PR-path matrix runs-on with a clean-room row (round 12)" "$fx/bad-pr-matrix-clean-room"
expect_red "PR-path inline strategy flow-map matrix with a clean-room row (round 13)" "$fx/bad-pr-matrix-clean-room-inline"
expect_red "PR-path multi-line inline strategy flow-map matrix (round 14)" "$fx/bad-pr-matrix-clean-room-inline-multiline"
expect_red "PR-path strategy with the flow map opening on the next line (round 15)" "$fx/bad-pr-matrix-clean-room-nextline-brace"
expect_red "PR-path strategy with a split-brace flow map (round 15)" "$fx/bad-pr-matrix-clean-room-splitbrace"
expect_pass "push || schedule if is push-only (clean-room allowed)" "$fx/good-pushonly-or-schedule"
expect_red "clean-room label in a different case on a PR job" "$fx/bad-clean-room-case"
expect_red "release word only in the job display name (ship: name Publish crate) on tier2" "$fx/bad-release-display-name"
expect_red "release-named job in a workflow_call-only callee on a tier2 label" "$fx/bad-release-named-job-callee-only"
expect_pass "matrix-driven GPU release lane (exemption under operator review, pinned here)" "$fx/good-release-matrix-gpu"
expect_red "matrix release lane whose labels name a spot seat (exemption narrowed)" "$fx/bad-release-matrix-spot"
expect_red "matrix release lane whose runner expression names a spot seat" "$fx/bad-release-matrix-expr-spot"
expect_red "matrix release lane driven by a non-labels key (pool) on a spot seat" "$fx/bad-release-matrix-pool-key"
expect_red "matrix release lane with a flow-map row naming a spot seat" "$fx/bad-release-matrix-flowmap-row"
expect_red "matrix release lane whose runs-on falls back across keys (pool || labels)" "$fx/bad-release-matrix-fallback-key"
expect_red "matrix release lane with a flow runs-on list holding a literal spot label" "$fx/bad-release-matrix-flow-list-literal"
expect_red "matrix release lane with a block runs-on list holding a literal spot label" "$fx/bad-release-matrix-block-list-literal"
expect_red "matrix release lane whose matrix is an indirect expression (labels not visible, fail closed)" "$fx/bad-release-matrix-indirect"
expect_red "indirect release matrix plus an unrelated step with: labels clean-room (counter scoped to matrix rows)" "$fx/bad-release-matrix-indirect-step-with"
expect_red "matrix release lane whose labels is a multi-line flow sequence hiding a spot seat" "$fx/bad-release-matrix-multiline-flow"
expect_red "matrix labels row with a space before the colon (labels :) naming a spot seat" "$fx/bad-release-matrix-space-before-colon"
expect_red "matrix labels naming BURST-X64 in upper case (labels are case-insensitive)" "$fx/bad-release-matrix-burst-uppercase"
expect_red "matrix quoted key with a space before the colon (\"labels\" :) naming a spot seat" "$fx/bad-release-matrix-quoted-key-space"
expect_red "block-form tags: trigger in a file not named as a release" "$fx/bad-tags-block"
expect_red "reusable workflow_call callee with a clean-room PR-path job" "$fx/bad-callee"
expect_red "publish-named job on a static tier2 label on push" "$fx/bad-publish-named"
expect_red "matrix labels row tier2+cuda (allowlist: not an allowed array)" "$fx/bad-release-matrix-tier2-cuda"
expect_red "matrix labels row ffmpeg+cuda (spot seat label)" "$fx/bad-release-matrix-ffmpeg-cuda"
expect_red "matrix flow-map row spot+cuda" "$fx/bad-release-matrix-spot-cuda-flow"
expect_red "release job with job-level uses: and no runs-on (unjudged callee)" "$fx/bad-release-uses-delegate"
expect_red "release job runs-on clean-room array plus a generic extra label" "$fx/bad-release-extra-generic-label"
expect_pass "release job on the sanctioned release row (clean-room, release; RUNNER-LABELS-PLAN step 3)" "$fx/good-release-label"
expect_pass "release job on the clean-room release set without X64 (ruling 2; main rc-cut.yml shape)" "$fx/good-release-no-x64"
expect_red "release job with an unknown label beyond the release set (fail closed)" "$fx/bad-release-unknown-label"
expect_red "agy8: '0x0' is not a decided zero: the if is undecided, so the clean-room job lands on pull_request" "$fx/bad-agy8-hex-0x0"
expect_red "agy8: '0x1' == 1 is not decided: the clean-room job lands on pull_request" "$fx/bad-agy8-hex-0x1"
expect_red "agy8: with.runs_on as a number is refused (fail closed)" "$fx/bad-agy8-with-runs-on-number"
expect_red "agy8: with.runs_on as a map is refused (fail closed)" "$fx/bad-agy8-with-runs-on-map"
expect_red "agy8: with.runs_on left empty (null) is refused (fail closed)" "$fx/bad-agy8-with-runs-on-null"
expect_red "agy9: workflow_call release job routes on release, a caller event (every caller event judged)" "$fx/bad-agy9-workflow-call-release-caller-event"
expect_red "agy9: workflow_call publish job routes on push, a caller event (every caller event judged)" "$fx/bad-agy9-workflow-call-push-caller"
expect_red "agy9: reusable with.runs_on literal routing tier2 on a workflow_call push path" "$fx/bad-agy9-reusable-workflow-call-push"
expect_red "agy9: fromJSON clean-room label padded with blanks is trimmed and judged" "$fx/bad-agy9-pr-padded-clean-room"
expect_red "agy9: matrix JSON row clean-room label padded with blanks is trimmed and judged" "$fx/bad-agy9-pr-padded-matrix-row"
expect_red "agy9: a blank JSON label is refused (fail closed)" "$fx/bad-agy9-pr-blank-json-label"
expect_red "agy9: with.runs_on sequence with an expression element is shape-refused" "$fx/bad-agy9-uses-sequence-expression"
expect_red "agy9: with.runs_on empty sequence is shape-refused" "$fx/bad-agy9-uses-empty-sequence"
expect_red "agy9: with.runs_on blank string is shape-refused" "$fx/bad-agy9-uses-blank-string"
expect_red 'agy10: a matrix row holding a ${{ }} expression is refused (fail closed)' "$fx/bad-agy10-matrix-expr-row"
expect_red "agy10: case-variant matrix keys (labels and Labels) are refused" "$fx/bad-agy10-matrix-case-dup-key"
expect_red "agy10: push.tags-ignore is a tag trigger: the release clean-room rule applies" "$fx/bad-agy10-tags-ignore"
expect_red "agy10: reusable literal runs_on routing tier2 on workflow_run is red" "$fx/bad-agy10-reusable-workflow-run"
expect_red "agy10: mini-probe name with release words after an expression is judged" "$fx/bad-agy10-probe-release-name"
expect_red "discriminating label: pull_request self-hosted arm with only self-hosted/Linux/X64 is red" "$fx/bad-runner-labels-nondiscrim"
expect_pass "discriminating label: tier2 pool label on pull_request passes" "$fx/good-runner-labels-tier2"
expect_pass "operator input runner label on a workflow_dispatch-only file passes" "$fx/good-dispatch-operator-label"
expect_red "operator input runner label on a file that also runs on push is red" "$fx/bad-dispatch-operator-label-push"
expect_pass "real .github/workflows" "$here/../.github/workflows"

# Release workflows must exist in the real tree: a missing one passed silently before (review of #7781).
# DEVOPS-001 folded rc-cut.yml into binary-release.yml (job `cut`), so verify both release files and the folded job.
for f in release.yml binary-release.yml; do
    if [ -f "$here/../.github/workflows/$f" ]; then
        echo "ok    real tree has $f"
    else
        echo "FAIL  real tree has no $f"
        fail=1
    fi
done
if grep -q '^  cut:$' "$here/../.github/workflows/binary-release.yml"; then
    echo "ok    binary-release.yml has folded rc-cut job (cut)"
else
    echo "FAIL  binary-release.yml missing folded rc-cut job (cut)"
    fail=1
fi

exit "$fail"
