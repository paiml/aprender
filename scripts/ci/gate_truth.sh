#!/bin/sh
# GATE-TRUTH-001 A (USF 12a): classify one gate result as exactly one of
#   PASS                 the gate section passed
#   DEFECT <file:line>   the gate failed and its log names a file:line inside a changed hunk of the PR
#   INFRA                anything else: lane skipped, runner missing, tool missing, outage, cancelled, no result
# usage: gate_truth.sh RESULT [LOG] [CHANGED]
#   RESULT   the gate section result (success, failure, cancelled, skipped, missing, ...)
#   LOG      the failed job's log text (optional; absent means no defect can be named)
#   CHANGED  the PR's changed hunks, one per line: path:first_line:last_line (optional)
# Recognised log forms: `path:line` (generic), rustc `--> path:line:col`, and `panicked at path:line:col`.
# A named line counts only when it lies inside a changed hunk range (a line outside every hunk is INFRA).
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
    P='[A-Za-z0-9_./-]+\.[A-Za-z0-9]+:[0-9]+'
    refs=$(grep -oE "(-->[[:space:]]+|panicked at )?$P" "$log" 2>/dev/null \
        | sed -E 's/^(-->[[:space:]]+|panicked at )//' || true)
    for ref in $refs; do
        f=${ref%:*}
        n=${ref##*:}
        # a hunk is in the diff when path matches and the line is within its first..last range
        if awk -F: -v p="$f" -v n="$n" '$1 == p && n + 0 >= $2 + 0 && n + 0 <= $3 + 0 { hit = 1 } END { exit !hit }' "$changed"; then
            echo "DEFECT $f:$n"
            exit 0
        fi
    done
fi
echo INFRA
