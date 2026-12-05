#!/usr/bin/env bash
# Guard: cuda-nightly.yml has NO active schedule trigger (qwen35 batched-prefill
# serve regression, #3596 / #4214). The lane stays runnable by workflow_dispatch.
# Usage: check_cuda_nightly_schedule.sh [WORKFLOW]
#
# Fails closed. Only whole-line comments (a line whose first non-blank character
# is '#') are ignored, so a trigger written in flow style, quoted, or after an
# inline '#' is still seen. A commented-out trigger still passes.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
wf="${1:-$here/../.github/workflows/cuda-nightly.yml}"

if [ ! -f "$wf" ] || [ ! -r "$wf" ]; then
    echo "FAIL cuda-nightly schedule guard: cannot read $wf"
    exit 1
fi

# Active text: the workflow with whole-line comments removed.
active="$(sed -e '/^[[:space:]]*#/d' -- "$wf")"

# A trigger key is schedule: or cron: (bare or quoted, block or flow style).
key='(^|[^[:alnum:]_-])["'\'']?'
if printf '%s\n' "$active" | grep -Eq "${key}(schedule|cron)[\"']?[[:space:]]*:"; then
    echo "FAIL cuda-nightly schedule guard: an active schedule trigger is present in $wf"
    exit 1
fi

if ! printf '%s\n' "$active" | grep -Eq "${key}workflow_dispatch[\"']?[[:space:]]*:"; then
    echo "FAIL cuda-nightly schedule guard: workflow_dispatch trigger is missing in $wf"
    exit 1
fi

echo "PASS cuda-nightly schedule guard: no active schedule trigger; workflow_dispatch present"
