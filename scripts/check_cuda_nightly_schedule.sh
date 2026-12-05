#!/usr/bin/env bash
# Guard: cuda-nightly.yml has NO active schedule trigger (qwen35 batched-prefill
# serve regression, #3596 / #4214). The lane stays runnable by workflow_dispatch.
# Usage: check_cuda_nightly_schedule.sh [WORKFLOW]
#
# The workflow is parsed as YAML with yq (the same parser CI's pr-gate uses), so
# flow style, quoted or explicit keys, anchors, aliases, merge keys, tags and
# CR line breaks are resolved the way GitHub reads them. Only the parsed top-level
# on: value is judged. Any key named schedule or cron anywhere under it fails,
# and so does a parse error or a missing workflow_dispatch trigger (fail closed).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
wf="${1:-$here/../.github/workflows/cuda-nightly.yml}"

if [ ! -f "$wf" ] || [ ! -r "$wf" ]; then
    echo "FAIL cuda-nightly schedule guard: cannot read $wf"
    exit 1
fi

if ! on_json="$(yq -o=json '.on' "$wf" 2>/dev/null)"; then
    echo "FAIL cuda-nightly schedule guard: $wf does not parse as YAML"
    exit 1
fi

if [ -z "$on_json" ] || [ "$on_json" = "null" ]; then
    echo "FAIL cuda-nightly schedule guard: no top-level on: trigger block in $wf"
    exit 1
fi

if ! jq -e 'type == "object"' <<<"$on_json" >/dev/null; then
    echo "FAIL cuda-nightly schedule guard: on: in $wf is not a mapping of triggers"
    exit 1
fi

if jq -e '[.. | objects | keys[] | select(test("schedule|cron"; "i"))] | length > 0' \
    <<<"$on_json" >/dev/null; then
    echo "FAIL cuda-nightly schedule guard: an active schedule trigger is in the on: block of $wf"
    exit 1
fi

if ! jq -e 'has("workflow_dispatch")' <<<"$on_json" >/dev/null; then
    echo "FAIL cuda-nightly schedule guard: workflow_dispatch trigger is missing from the on: block of $wf"
    exit 1
fi

echo "PASS cuda-nightly schedule guard: no active schedule trigger; workflow_dispatch present"
