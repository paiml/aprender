#!/bin/sh
# GATE-TRUTH-001 A slice 2 (ORDER 143): one verdict over the failing lanes of a gate.
# usage: gate_verdict.sh CHANGED ATTEMPT < MANIFEST
#   MANIFEST  one line per lane the gate requires: NAME<TAB>RESULT<TAB>LOG ('-' = no uploaded log)
#   CHANGED   the PR's changed hunks (path:first:last), as for gate_truth.sh
#   ATTEMPT   1 on the first verdict; an INFRA verdict on attempt 1 asks for one re-run (RERUN)
# Prints one line: PASS | DEFECT path:line | RERUN | INFRA. A DEFECT in any lane beats INFRA.
# A success lane is skipped; every other result is classified by gate_truth.sh.
set -eu
changed=${1:-/dev/null}
attempt=${2:-1}
here=$(cd "$(dirname "$0")" && pwd)
verdict=PASS
while IFS="$(printf '\t')" read -r lane res log; do
    [ "$res" = success ] && continue
    [ "$log" = - ] && log=/dev/null
    v=$("$here/gate_truth.sh" "$res" "$log" "$changed")
    case "$v" in
    DEFECT*) echo "$v"; exit 0 ;;
    INFRA) verdict=INFRA ;;
    esac
done
if [ "$verdict" = INFRA ] && [ "$attempt" = 1 ]; then echo RERUN; else echo "$verdict"; fi
