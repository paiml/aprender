#!/usr/bin/env bash
# Poka-yoke: every inline self-hosted CI job MUST pin a discriminating runner
# label, so a job can never silently land on the wrong self-hosted runner.
#
# Root cause it guards (aprender#2269): GitHub auto-assigns self-hosted/Linux/X64
# as DEFAULT labels that cannot be removed, so a GPU dev runner (lambda-4090)
# matched the bare `[self-hosted, X64, Linux]` selector and the mutants job ran
# there — a box with no sovereign-ci registry — failing non-deterministically.
#
# Rule: any `runs-on:` that names `self-hosted` must ALSO name one of:
#   - clean-room  (the provisioned sovereign-ci pool: registry + cached image)
#   - a GPU label: cuda | gpu | rtx4090 | ada | blackwell | gb10
#   - a macOS label: apple-silicon | m4 | mini-builder
# Reusable-workflow jobs (`uses:`) have no `runs-on` and are naturally exempt.
# GitHub-hosted jobs (ubuntu-latest, …) don't name self-hosted and are exempt.
set -euo pipefail
cd "$(dirname "$0")/.."

# perf-solo (PERF-013, infra#338): one box, intel-clean-room-16, deliberately WITHOUT clean-room so
# general pool work cannot queue in front of a speed measurement. A one-box label discriminates.
# mini-builder (#4292, infra#1042): the mini's dedicated repo-level release runner, labelled
# self-hosted,macOS,ARM64,mini-builder and "used only via mini-builder so it never joins the
# general pool" (operator, via the cop). Also a one-box label.
# review-light (#4729): one runner on intel-clean-room-15, same unit and isolation as the
# clean-room pool, deliberately WITHOUT clean-room so build jobs cannot queue in front of
# pr-review-quorum `present` (a seconds-long check). A one-box label, like perf-solo.
# kfocus (#5889): the Kubuntu Focus host's own label; one box, so it discriminates like perf-solo.
# mq: the merge-queue / kfocus-host seats' label (kfocus-mq, kfocus-mq-2 carry only this; no seat ever carried
# `kfocus`, AC-1430-SAT). Not the PR pool; kfocus-shadow-lab (LAB, dispatch only) selects it.
# pr-x64 (ORDER 238): the spot PR pool's label, meant for spot PR seats only (not verified here: the runner list is 403 to
# the fleet tokens). This guard only says the label discriminates; it does NOT check the event. Event routing is pinned
# only for mg-reuse-self-test and preflight (falsification_pr_spot_labels.rs event_split); pr-fast is pull_request-only by its if:.
DISCRIM='clean-room|cuda|gpu|rtx4090|ada|blackwell|gb10|apple-silicon|m4|perf-solo|mini-builder|review-light|kfocus|mq|pr-x64|spot'
# A trailing `# comment` is not part of the selector: a label named only in a comment must not pass.
strip_comment() { sed -E 's/[[:space:]]+#.*$//' <<< "$1"; }
discriminates() { grep -q 'self-hosted' <<< "$1" && grep -qE "$DISCRIM" <<< "$(strip_comment "$1")"; }

if [ "${1:-}" = "--self-test" ]; then
  t=0; f=0
  row() { # row WANT SELECTOR
    if discriminates "$2"; then got=match; else got=nomatch; fi
    if [ "$got" = "$1" ]; then t=$((t + 1)); else f=$((f + 1)); echo "FAIL: want $1 for: $2"; fi
  }
  row match 'runs-on: [self-hosted, Linux, X64, clean-room]'
  row match 'runs-on: [self-hosted, Linux, X64, mq]'
  row match 'runs-on: [self-hosted, Linux, X64, mq]  # kfocus host'
  row match 'runs-on: [self-hosted, Linux, X64, perf-solo]'
  row match 'runs-on: [self-hosted, Linux, X64, pr-x64, aprender]'
  row nomatch 'runs-on: [self-hosted, Linux, X64, aprender]  # pr-x64'
  row nomatch 'runs-on: [self-hosted, Linux, X64]'
  row nomatch 'runs-on: [self-hosted, Linux, X64]  # kfocus, mq, clean-room'
  row nomatch 'runs-on: [self-hosted, Linux, X64, tier2]'
  echo "check_runner_labels self-test: $t passed, $f failed"
  [ "$f" -eq 0 ]
  exit
fi

fail=0

while IFS=: read -r file line sel; do
  # Only inline self-hosted selectors.
  grep -q 'self-hosted' <<< "$sel" || continue
  if ! discriminates "$sel"; then
    echo "::error file=${file},line=${line}::self-hosted job lacks a discriminating runner label (need clean-room or a GPU/macOS label): ${sel# }"
    fail=1
  fi
done < <(grep -rnE '^[[:space:]]*runs-on:.*self-hosted' .github/workflows/*.yml 2>/dev/null)

if [ "$fail" -ne 0 ]; then
  echo "FAIL: pin each self-hosted job to a provisioned pool (clean-room) or a GPU/macOS label." >&2
  echo "      Bare [self-hosted, X64, Linux] can land on ANY self-hosted runner (incl. GPU dev boxes)." >&2
  exit 1
fi
echo "✓ check_runner_labels: every self-hosted job pins a discriminating runner label"
