#!/usr/bin/env bash
# Guard: cuda-nightly.yml has NO active schedule trigger (qwen35 batched-prefill
# serve regression, #3596 / #4214). The lane stays runnable by workflow_dispatch.
# Usage: check_cuda_nightly_schedule.sh [WORKFLOW]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
wf="${1:-$here/../.github/workflows/cuda-nightly.yml}"

if [ ! -r "$wf" ]; then
    echo "FAIL cuda-nightly schedule guard: cannot read $wf"
    exit 1
fi

# An active trigger is a line that is `schedule:` or `- cron:` with no leading '#'.
if grep -Eq '^[[:space:]]*(schedule:|-[[:space:]]*cron:)' "$wf"; then
    echo "FAIL cuda-nightly schedule guard: an active schedule trigger is present in $wf"
    exit 1
fi

if ! grep -Eq '^[[:space:]]*workflow_dispatch:' "$wf"; then
    echo "FAIL cuda-nightly schedule guard: workflow_dispatch trigger is missing in $wf"
    exit 1
fi

echo "PASS cuda-nightly schedule guard: no active schedule trigger; workflow_dispatch present"
