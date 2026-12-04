#!/usr/bin/env bash
# shard_explicit_jq_test.sh — falsifier for the jq pin in the workspace-test-shard
# "Integration tests" step (ci/sections.yml).
#
# WHY THIS EXISTS
# ---------------
# Run 47380546427, job 145238657503 (workspace-test-shard 2/4) ran the explicit-test
# fragments inside the sovereign-ci image. The image ships no jq, so
# scripts/check_one_gate_parity.sh --self-test printed `one-gate: --live requires jq`
# and the shard went red. The host job pins yq into <workspace>/.ci-bin and prefixes
# PATH with it; jq must be staged the same way, pinned and sha256-verified, or the
# image's PATH has no jq at all.
#
# WHAT IT CHECKS (structure of the step text, read from the file on disk)
#   1. the "Integration tests" step of the workspace-test-shard section stages a jq
#      download for BOTH arches, using the upstream jq-1.8.2 URLs;
#   2. the sha256 literals in that step equal the ones ci.yml pins for jq 1.8.2
#      (the same checksums, not a new trust root);
#   3. the step verifies the checksum (`sha256sum -c`) and puts the binary at
#      ${GITHUB_WORKSPACE}/.ci-bin/jq, the path the container's PATH prefix reads;
#   4. the step does not soften the check (no `|| true`, no `continue-on-error`).
#
# Exit 0 = all rows hold. Any miss prints the row and exits 1.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
sections="$root/ci/sections.yml"
ci_yml="$root/.github/workflows/ci.yml"

fail=0
row() { # $1 = label, $2 = 0|1 (1 = holds)
  if [ "$2" = 1 ]; then printf 'ok    %s\n' "$1"; else printf 'FAIL  %s\n' "$1"; fail=1; fi
}

# Extract the run/env text of the "Integration tests" step inside the
# workspace-test-shard section (from its header line up to the next top-level job).
block=$(awk '
  /^  workspace-test-shard:$/ { in_sec = 1; next }
  in_sec && /^  [A-Za-z0-9_-]+:$/ { in_sec = 0 }
  in_sec && /- name: Integration tests$/ { in_step = 1; print; next }
  in_step && /- name:/ { in_step = 0 }
  in_step { print }
' "$sections")

if [ -z "$block" ]; then
  row "workspace-test-shard has an 'Integration tests' step" 0
  exit 1
fi
row "workspace-test-shard has an 'Integration tests' step" 1

has() { grep -Fq -- "$1" <<<"$block"; }

has 'jq-linux-amd64' && row "stages the amd64 upstream jq-1.8.2 asset" 1 || row "stages the amd64 upstream jq-1.8.2 asset" 0
has 'jq-linux-arm64' && row "stages the arm64 upstream jq-1.8.2 asset" 1 || row "stages the arm64 upstream jq-1.8.2 asset" 0

amd_sha=b1c22172dd303f3be49e935aa56aa48a8b7a46e0bc838b4997d3bb451495870f
arm_sha=8b85c817833814ddca00a144c33705546355afccf0cf39b188f3cdb48b852309
has "$amd_sha" && row "amd64 sha256 equals the ci.yml pin" 1 || row "amd64 sha256 equals the ci.yml pin" 0
has "$arm_sha" && row "arm64 sha256 equals the ci.yml pin" 1 || row "arm64 sha256 equals the ci.yml pin" 0

# The same pins must exist in ci.yml; a drift between the two is a red row here.
if grep -Fq "$amd_sha" "$ci_yml" && grep -Fq "$arm_sha" "$ci_yml"; then
  row "ci.yml still carries both jq pins (single source of the checksums)" 1
else
  row "ci.yml still carries both jq pins (single source of the checksums)" 0
fi

has 'sha256sum -c' && row "verifies the download with sha256sum -c" 1 || row "verifies the download with sha256sum -c" 0
has '${GITHUB_WORKSPACE}/.ci-bin/jq' && row "stages jq at \${GITHUB_WORKSPACE}/.ci-bin/jq" 1 || row "stages jq at \${GITHUB_WORKSPACE}/.ci-bin/jq" 0

if grep -E 'jq' <<<"$block" | grep -Eq '\|\| *true|continue-on-error'; then
  row "the jq step does not soften its failure (no '|| true', no continue-on-error)" 0
else
  row "the jq step does not soften its failure (no '|| true', no continue-on-error)" 1
fi

exit "$fail"
