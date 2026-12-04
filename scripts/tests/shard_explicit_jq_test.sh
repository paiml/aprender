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
#   5. MUTATION ROWS: the same checks run against copies of the file with one
#      softening or one leak each. Every mutant must turn the check red; a mutant
#      that stays green is a row that FAILs here, so the falsifier cannot go dead.
#
# Exit 0 = all rows hold. Any miss prints the row and exits 1.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
real="$root/ci/sections.yml"
ci_yml="$root/.github/workflows/ci.yml"
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp:?}"' EXIT

fail=0
row() { # $1 = label, $2 = 0|1 (1 = holds)
  if [ "$2" = 1 ]; then printf 'ok    %s\n' "$1"; else printf 'FAIL  %s\n' "$1"; fail=1; fi
}

# verify_file FILE: prints one row per check for FILE's workspace-test-shard
# Integration step. Sets the global `fail` and returns it (0 = all rows hold).
verify_file() {
  local sections="$1" block amd_sha arm_sha
  fail=0

  # Extract the run/env text of the "Integration tests" step inside the
  # workspace-test-shard section (from its header line up to the next top-level job).
  # A step ends at the next step item (six-space indent) and the section ends at the
  # next job header or column-0 key; both clear in_step, so a later job's lines
  # (job-level keys, unnamed steps) never leak into this block.
  block=$(awk '
    /^  workspace-test-shard:$/ { in_sec = 1; next }
    in_sec && (/^  [A-Za-z0-9_-]+:$/ || /^[^ \t#]/) { in_sec = 0; in_step = 0; next }
    in_sec && /^      - name: Integration tests$/ { in_step = 1; print; next }
    in_step && /^      - / { in_step = 0 }
    in_step { print }
  ' "$sections" | sed -E '/^[[:space:]]*#/d')
  # Whole comment lines are dropped above, before any check reads the block: a comment
  # that names a check (say, `sha256sum -c`) is not the check.

  if [ -z "$block" ]; then
    row "workspace-test-shard has an 'Integration tests' step" 0
    return 1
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

  # continue-on-error is a step-level key with no 'jq' on its line, so it is checked on
  # the whole block (any value other than false softens the step). `|| true` is checked
  # only on jq lines: the yq version probe in this step legitimately ends in `|| true`.
  local cont jqs softened=0
  cont=$(grep -E '^[[:space:]]*continue-on-error:' <<<"$block") || cont=""
  jqs=$(grep -E 'jq' <<<"$block") || jqs=""
  if [ -n "$cont" ] && grep -Eqv ':[[:space:]]*false[[:space:]]*$' <<<"$cont"; then softened=1; fi
  if grep -Eq '\|\| *true' <<<"$jqs"; then softened=1; fi
  if [ "$softened" = 0 ]; then
    row "the jq step does not soften its failure (no '|| true', no continue-on-error)" 1
  else
    row "the jq step does not soften its failure (no '|| true', no continue-on-error)" 0
  fi
  # The guard reads step text INCLUDING comments: a comment inside a run block is part of
  # the run string it scans, so a script path named in a comment makes the step look like
  # it runs that script. The raw step text (comments kept) must not name the one-gate
  # parity script, which make guards-local cannot reach (run 47380546427's guard-tree red).
  local raw
  raw=$(awk '
    /^  workspace-test-shard:$/ { in_sec = 1; next }
    in_sec && (/^  [A-Za-z0-9_-]+:$/ || /^[^ \t#]/) { in_sec = 0; in_step = 0; next }
    in_sec && /^      - name: Integration tests$/ { in_step = 1; print; next }
    in_step && /^      - / { in_step = 0 }
    in_step { print }
  ' "$sections")
  if grep -Fq 'check_one_gate_parity.sh' <<<"$raw"; then
    row "the step text (comments included) does not name scripts/check_one_gate_parity.sh" 0
  else
    row "the step text (comments included) does not name scripts/check_one_gate_parity.sh" 1
  fi
  return "$fail"
}

# quiet_verify FILE: verify_file's status for FILE, without its rows, and with the
# caller's `fail` restored (a mutant's red rows must not turn the whole run red).
quiet_verify() {
  local saved="$fail" rc=0
  verify_file "$1" >/dev/null 2>&1 || rc=$?
  fail="$saved"
  return "$rc"
}

# Baseline: the real file must hold every row.
if verify_file "$real"; then :; else fail=1; fi

# Fixture: the shard job cut at the end of its Integration step (so that step is the
# LAST step of the job), followed by a later job carrying content that must not leak
# into the shard step: a job-level continue-on-error and an unnamed jq `|| true`.
base="$tmp/base.yml"
awk '
  # The name appears twice in sections.yml (a pins block, then the job): every header
  # line opens a span, and a job header closes it without ending the whole scan.
  /^  workspace-test-shard:$/ { s = 1 }
  s && /^  [A-Za-z0-9_-]+:$/ && !/^  workspace-test-shard:$/ { s = 0 }
  s && /^      - name: / { if (seen) exit; if (/Integration tests$/) seen = 1 }
  s { print }
' "$real" > "$base"
cat >> "$base" <<'EOF'
  later-job:
    continue-on-error: true
    runs-on: ubuntu-latest
    steps:
      - run: jq --version || true
      - run: echo later | sha256sum -c -
EOF

if quiet_verify "$base"; then
  row "clean fixture: a later job's continue-on-error and unnamed jq '|| true' do not leak into the step" 1
else
  row "clean fixture: a later job's continue-on-error and unnamed jq '|| true' do not leak into the step" 0
fi

# mutant_caught LABEL FILE: the mutant must turn verify_file red.
mutant_caught() {
  if quiet_verify "$2"; then
    row "mutant survived (must be red): $1" 0
  else
    row "mutant caught: $1" 1
  fi
}

# M1: the Integration step is softened with a step-level continue-on-error.
sed '/^      - name: Integration tests$/a\        continue-on-error: true' "$real" > "$tmp/m1.yml"
mutant_caught "continue-on-error: true on the Integration step" "$tmp/m1.yml"

# M2: the checksum verification is softened with `|| true`.
sed '/\.ci-bin\/jq" | sha256sum -c -$/ s/-c -$/-c - || true/' "$real" > "$tmp/m2.yml"
mutant_caught "|| true on the sha256sum -c line" "$tmp/m2.yml"

# M3: the checksum verification is removed from the shard step; the later job still
# has a sha256sum -c line. Leaked content from that job would hide the removal.
sed -e '/\.ci-bin\/jq" | sha256sum -c -$/ s/ | sha256sum -c -$//' \
  -e '/jq --version || true/d' \
  -e '/^  later-job:$/,$ { /continue-on-error: true/d; }' "$base" > "$tmp/m3.yml"
mutant_caught "sha256sum -c removed from the step, kept in a later job" "$tmp/m3.yml"
# M3 must be caught on its own row: the later job must carry no continue-on-error, or a
# leaking extractor would turn M3 red for the softening row instead of the checksum row.
later_job=$(sed -n '/^  later-job:$/,$p' "$tmp/m3.yml")
if grep -Fq 'continue-on-error' <<<"$later_job"; then
  row "M3 fixture: the later job has no continue-on-error (M3 is caught on the checksum row)" 0
else
  row "M3 fixture: the later job has no continue-on-error (M3 is caught on the checksum row)" 1
fi

# M4: the curl download is softened with `|| true` (a guard that already holds).
sed '/curl -fsSL/ s/$/ || true/' "$real" > "$tmp/m4.yml"
mutant_caught "|| true on the curl download" "$tmp/m4.yml"

# M5: the real sha256sum -c line is deleted from the step, and a comment in the same step
# still names `sha256sum -c`. A comment is not a check: the mutant must turn red.
sed -e '/ci-bin\/jq" | sha256sum -c -$/d' \
  -e '/^          chmod +x/i\          # the download is checked with sha256sum -c below' "$real" > "$tmp/m5.yml"
mutant_caught "real sha256sum -c deleted, a comment in the step still names it" "$tmp/m5.yml"

exit "$fail"
