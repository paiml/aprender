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

# Every column-0 line must be a plain top-level key, a comment, blank, a document
# marker or an indented line. A quoted, explicit (?) or continuation line at
# column 0 is refused. The count of plain key lines must then equal the parsed
# top-level key count: a duplicate on:, or a decoy inside a scalar, makes them
# differ.
if ! doc="$(yq -o=json 'explode(.)' "$wf" 2>/dev/null)"; then
    echo "FAIL cuda-nightly schedule guard: $wf does not parse as YAML"
    exit 1
fi

if [ "$(jq -s 'length' <<<"$doc")" != "1" ]; then
    echo "FAIL cuda-nightly schedule guard: $wf must be exactly one YAML document"
    exit 1
fi

if grep -vqE '^([[:space:]]|#|$|---([[:space:]]|$)|[A-Za-z_][A-Za-z0-9_-]*:([[:space:]]|$))' "$wf"; then
    echo "FAIL cuda-nightly schedule guard: $wf has a column-0 line that is not a plain top-level key"
    exit 1
fi

raw_keys="$(grep -cE '^[A-Za-z_][A-Za-z0-9_-]*:([[:space:]]|$)' "$wf" || true)"
parsed_keys="$(jq 'keys | length' <<<"$doc")"
if [ "$raw_keys" != "$parsed_keys" ]; then
    echo "FAIL cuda-nightly schedule guard: top-level keys in $wf do not match the parsed document"
    exit 1
fi

if ! jq -e '[keys[] | select(test("^(on|true)$"; "i"))] == ["on"]' <<<"$doc" >/dev/null; then
    echo "FAIL cuda-nightly schedule guard: $wf has a duplicate or case-variant on: key"
    exit 1
fi

on_json="$(jq -c '.on' <<<"$doc")"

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
