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
# A `fromJSON('[...]')` expression is a ternary: every arm is a runner the job MAY land on, so each arm is judged.
#
# Usage: check_runner_labels.sh [--workflows DIR] | --self-test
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
# tier2 (ORDER 149, #7781): the dedicated spot PR pool. Its seats carry the `tier2` label and nothing that
# makes a job land on the general pool, so a tier2 selector discriminates like perf-solo.
# burst-x64, burst-public (spot burst pools, ci.yml PR_SPOT_OPTIN arms): each a dedicated pool label, not the bare default.
# pr-x64 (ORDER 238): the spot PR pool's label, meant for spot PR seats only (not verified here: the runner list is 403 to
# the fleet tokens). This guard only says the label discriminates; it does NOT check the event. Event routing is pinned
# only for mg-reuse-self-test and preflight (falsification_pr_spot_labels.rs event_split); pr-fast is pull_request-only by its if:.
DISCRIM='clean-room|cuda|gpu|rtx4090|ada|blackwell|gb10|apple-silicon|m4|perf-solo|mini-builder|review-light|kfocus|mq|tier2|pr-x64|burst-x64|burst-public'
# A trailing `# comment` is not part of the selector: a label named only in a comment must not pass.
strip_comment() { sed -E 's/[[:space:]]+#.*$//' <<< "$1"; }
discriminates() { grep -q 'self-hosted' <<< "$1" && grep -qE "$DISCRIM" <<< "$(strip_comment "$1")"; }

# An operator-input runner label (`"${{ inputs.runner_label }}"` as a list element) is judged by the human who
# dispatches the run. It is allowed only in a list form, and only when the file's sole trigger is workflow_dispatch:
# any PR, push, schedule, call, workflow_run or release trigger keeps it red (fail closed).
operator_input_list() {
  grep -qE '[$][{][{][[:space:]]*(inputs|github[.]event[.]inputs)[.][A-Za-z_]+[[:space:]]*[}][}]' <<< "$1" \
    && ! grep -qi 'fromJSON(' <<< "$1"
}
dispatch_only() {
  grep -qE '^[[:space:]]*workflow_dispatch[[:space:]]*:' "$1" || return 1
  ! grep -qE '^[[:space:]]*(pull_request|pull_request_target|push|schedule|workflow_call|workflow_run|release|merge_group)[[:space:]]*:|^on:[[:space:]]*\[[^#]*(pull_request|push|schedule|workflow_call|workflow_run|release|merge_group)' "$1"
}

# judge SELECTOR: a selector with no fromJSON is judged whole; a fromJSON expression is judged arm by arm.
# A fromJSON with no literal array to judge fails closed.
judge() {
  local sel arms arm rest
  sel=$(strip_comment "$(sed -E 's/^[[:space:]]*runs-on:[[:space:]]*//' <<< "$1")")
  # An expression is judged only in the fromJSON('[...]') form below. Any other ${{ }} (a ternary of plain
  # strings, a bare 'self-hosted' arm) is not something this script can judge: fail closed, never flat-match it.
  if grep -q '[$][{][{]' <<< "$sel" && ! grep -qi 'fromJSON(' <<< "$sel"; then return 1; fi
  # A `cond && fromJSON(...)` arm with no `||` fallback yields no runner when cond is false: fail closed.
  if grep -qi '&&[[:space:]]*fromJSON(' <<< "$sel" && ! grep -q '||' <<< "$sel"; then return 1; fi
  if ! grep -qi 'fromJSON(' <<< "$sel"; then discriminates "$sel"; return; fi
  arms=$(grep -oiE "fromJSON\('\[[^']*\]'\)" <<< "$sel" || true)
  [ -n "$arms" ] || return 1
  # Every fromJSON must be a literal array we can judge: an unjudgeable one (fromJSON(vars.X)) fails closed.
  [ "$(grep -oi 'fromJSON(' <<< "$sel" | wc -l)" -eq "$(grep -c . <<< "$arms")" ] || return 1
  # Every other arm of the ternary must be judged too. Remove the literal arms, the event comparisons and
  # the operators; any leftover (a bare 'self-hosted' fallback, a vars.X arm) is an unjudged arm: fail closed.
  rest=$(sed -E "s/fromJSON\('\[[^']*\]'\)//Ig;s/[A-Za-z_.]+ *(==|!=) *'[^']*'//g; s/&&|\|\||\\$\\{\\{|\\}\\}//g; s/[()]//g; s/[[:space:]]//g" <<< "$sel")
  [ -z "$rest" ] || return 1
  while IFS= read -r arm; do
    arm=$(sed -E "s/^fromJSON\('//I; s/'\)$//" <<< "$arm")
    discriminates "$arm" || return 1
  done <<< "$arms"
}

# check_dir DIR: prints one ::error per undiscriminating self-hosted selector; returns 1 if any.
check_dir() {
  local bad=0 file line sel f n=0
  # Anti-vacuity: a directory with no workflow files judges nothing, so it is RED, never green.
  for f in "$1"/*.yml "$1"/*.yaml; do [ -f "$f" ] && n=$((n + 1)); done
  if [ "$n" -eq 0 ]; then
    echo "::error::no workflow files (*.yml, *.yaml) under $1: nothing judged" >&2
    return 1
  fi
  while IFS=: read -r file line sel; do
    # Only inline self-hosted selectors; a label named only in a comment does not count.
    sel=$(strip_comment "$sel")
    grep -q 'self-hosted' <<< "$sel" || continue
    if ! judge "$sel"; then
      if operator_input_list "$sel" && dispatch_only "$file"; then continue; fi
      echo "::error file=${file},line=${line}::self-hosted job lacks a discriminating runner label (need clean-room or a GPU/macOS label): ${sel# }"
      bad=1
    fi
  done < <(grep -HnE '^[[:space:]]*runs-on:.*self-hosted' "$1"/*.yml "$1"/*.yaml 2>/dev/null || true)
  return "$bad"
}

wf_dir=.github/workflows
if [ "${1:-}" = "--workflows" ]; then
  [ $# -ge 2 ] || { echo "usage: $0 [--workflows DIR] | --self-test" >&2; exit 2; }
  wf_dir=$2
fi

if [ "${1:-}" = "--self-test" ]; then
  t=0; f=0
  row() { # row WANT SELECTOR
    if judge "$2"; then got=match; else got=nomatch; fi
    if [ "$got" = "$1" ]; then t=$((t + 1)); else f=$((f + 1)); echo "FAIL: want $1 for: $2"; fi
  }
  fixture() { # fixture WANT DIR: the checker over a fixture workflows dir
    local got=pass
    check_dir "$2" >/dev/null 2>&1 || got=red
    if [ "$got" = "$1" ]; then t=$((t + 1)); else f=$((f + 1)); echo "FAIL: want $1 for fixture: $2"; fi
  }
  row match 'runs-on: [self-hosted, Linux, X64, clean-room]'
  row match 'runs-on: [self-hosted, Linux, X64, mq]'
  row match 'runs-on: [self-hosted, Linux, X64, mq]  # kfocus host'
  row match 'runs-on: [self-hosted, Linux, X64, perf-solo]'
  row match 'runs-on: [self-hosted, Linux, tier2]'
  row match 'runs-on: [self-hosted, Linux, X64, tier2]'
  row match 'runs-on: [self-hosted, Linux, X64, pr-x64, aprender]'
  row nomatch 'runs-on: [self-hosted, Linux, X64, aprender]  # pr-x64'
  row nomatch 'runs-on: [self-hosted, Linux, X64]'
  row nomatch 'runs-on: [self-hosted, Linux, X64]  # kfocus, mq, clean-room'
  row match "runs-on: \${{ g.e == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}"
  row nomatch "runs-on: \${{ g.e == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\"]') }}"
  row nomatch "runs-on: \${{ g.e == 'pull_request' && fromJSON(vars.LABELS) || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}"
  row nomatch "runs-on: \${{ g.e == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || 'self-hosted' }}"
  row nomatch "runs-on: \${{ github.event_name == 'pull_request' && 'self-hosted' || 'clean-room' }}"
  row nomatch "runs-on: \${{ github.event_name == 'pull_request' && 'clean-room' || 'self-hosted' }}"
  row nomatch "runs-on: \${{ g.e == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || vars.RUNNER }}"
  row nomatch "runs-on: \${{ g.e == 'pull_request' && fromjson('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromjson('[\"self-hosted\",\"Linux\",\"X64\"]') }}"
  row nomatch "runs-on: \${{ g.e == 'pull_request' && FROMJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || FROMJSON('[\"self-hosted\",\"Linux\",\"X64\"]') }}"
  row match 'runs-on: [self-hosted, Linux, X64, clean-room] # fromJSON(x)'
  row nomatch 'runs-on: [self-hosted, Linux, X64] # clean-room'
  row nomatch "runs-on: \${{ g.e == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}"
  fixture pass scripts/tests/runner-labels/good-dispatch-operator-label
  fixture red scripts/tests/runner-labels/bad-dispatch-operator-label-push
  fixture pass scripts/tests/runner-labels/good-runner-labels-tier2
  fixture red scripts/tests/runner-labels/bad-runner-labels-nondiscrim
  echo "check_runner_labels self-test: $t passed, $f failed"
  [ "$f" -eq 0 ]
  exit
fi

if check_dir "$wf_dir"; then
  echo "✓ check_runner_labels: every self-hosted job pins a discriminating runner label"
else
  echo "FAIL: pin each self-hosted job to a provisioned pool (clean-room) or a GPU/macOS label." >&2
  echo "      Bare [self-hosted, X64, Linux] can land on ANY self-hosted runner (incl. GPU dev boxes)." >&2
  exit 1
fi
