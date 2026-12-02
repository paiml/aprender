#!/bin/sh
# GATE-TRUTH-001 A (USF 12a): classify one gate result as exactly one of
#   PASS                 the gate section passed
#   DEFECT <file:line>   the gate failed and its log names a file:line inside the PR diff
#   INFRA                anything else: lane skipped, runner missing, tool missing, outage, cancelled, no result
# usage: gate_truth.sh RESULT [LOG] [CHANGED_FILES]
#   RESULT         the gate section result (success, failure, cancelled, skipped, missing, ...)
#   LOG            the failed job's log text (optional; absent means no defect can be named)
#   CHANGED_FILES  the PR's changed paths, one per line (optional)
# Prints one line and exits 0. Only RESULT=failure can name a DEFECT; an INFRA red is re-run once by the caller.
set -eu
res=${1:-missing}
log=${2:-/dev/null}
changed=${3:-/dev/null}
case "$res" in
success) echo PASS; exit 0 ;;
failure) ;;
*) echo INFRA; exit 0 ;;
esac
if [ -r "$log" ] && [ -r "$changed" ]; then
    for ref in $(grep -oE '[A-Za-z0-9_./-]+\.[A-Za-z0-9]+:[0-9]+' "$log" 2>/dev/null || true); do
        f=${ref%:*}
        if grep -qxF -- "$f" "$changed"; then
            echo "DEFECT $ref"
            exit 0
        fi
    done
fi
echo INFRA
