#!/usr/bin/env bash
# Guard: cuda-nightly.yml has NO active schedule trigger (qwen35 batched-prefill
# serve regression, #3596 / #4214). The lane stays runnable by workflow_dispatch.
# Usage: check_cuda_nightly_schedule.sh [WORKFLOW]
#
# Fails closed. This is a line guard, not a YAML parser, so it refuses broadly:
# only whole-line comments (first non-blank character '#') are ignored. On the
# remaining text it fails on the words schedule or cron in any form (bare,
# quoted, flow, spaced, explicit '?' key, inline) and on any \x \u \U escape,
# which could hide the words inside a key. A commented-out trigger passes.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
wf="${1:-$here/../.github/workflows/cuda-nightly.yml}"

if [ ! -f "$wf" ] || [ ! -r "$wf" ]; then
    echo "FAIL cuda-nightly schedule guard: cannot read $wf"
    exit 1
fi

# Active text: the workflow with whole-line comments removed.
active="$(sed -e '/^[[:space:]]*#/d' -- "$wf")"

if printf '%s\n' "$active" | grep -Eiq 'schedule|cron|\\[xuU]'; then
    echo "FAIL cuda-nightly schedule guard: an active schedule trigger (or an escape that could hide one) is present in $wf"
    exit 1
fi

if ! printf '%s\n' "$active" | grep -Eq '(^|[^[:alnum:]_-])["'\'']?workflow_dispatch["'\'']?[[:space:]]*:'; then
    echo "FAIL cuda-nightly schedule guard: workflow_dispatch trigger is missing in $wf"
    exit 1
fi

echo "PASS cuda-nightly schedule guard: no active schedule trigger; workflow_dispatch present"
