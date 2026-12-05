#!/usr/bin/env bash
# Guard: cuda-nightly.yml has NO active schedule trigger (qwen35 batched-prefill
# serve regression, #3596 / #4214). The lane stays runnable by workflow_dispatch.
# Usage: check_cuda_nightly_schedule.sh [WORKFLOW]
#
# Only the top-level on: block decides triggers, so only that block is judged.
# This is a line guard, not a YAML parser, so it refuses broadly inside the block:
#   - the words schedule or cron in any form (bare, quoted, flow, spaced, inline);
#   - any \x \u \U escape, and any backslash at end of line (a double-quoted key
#     can be split across lines with a trailing backslash);
#   - an explicit '?' key or a '!' tag, which hide keys from the line match.
# workflow_dispatch must be a two-space-indented key line in that block.
# Whole-line comments are ignored, so a commented-out trigger passes.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
wf="${1:-$here/../.github/workflows/cuda-nightly.yml}"

if [ ! -f "$wf" ] || [ ! -r "$wf" ]; then
    echo "FAIL cuda-nightly schedule guard: cannot read $wf"
    exit 1
fi

# Active text: the workflow with whole-line comments removed.
active="$(sed -e '/^[[:space:]]*#/d' -- "$wf")"

# The top-level on: block: from the on: line to the next unindented key.
block="$(printf '%s\n' "$active" | awk '
    /^["'\'']?on["'\'']?[[:space:]]*:/ { f = 1; print; next }
    f && /^[^[:space:]]/ { f = 0 }
    f { print }
')"

if [ -z "$block" ]; then
    echo "FAIL cuda-nightly schedule guard: no top-level on: block in $wf"
    exit 1
fi

if printf '%s\n' "$block" | grep -Eiq 'schedule|cron|\\[xuU]|\\[[:space:]]*$|(^|[[:space:]{,[-])[?!]'; then
    echo "FAIL cuda-nightly schedule guard: an active schedule trigger (or a construct that could hide one) is in the on: block of $wf"
    exit 1
fi

if ! printf '%s\n' "$block" | grep -Eq '^[[:space:]]{2}workflow_dispatch:'; then
    echo "FAIL cuda-nightly schedule guard: workflow_dispatch trigger is missing from the on: block of $wf"
    exit 1
fi

echo "PASS cuda-nightly schedule guard: no active schedule trigger; workflow_dispatch present"
