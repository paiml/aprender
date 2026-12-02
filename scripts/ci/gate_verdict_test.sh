#!/bin/sh
# GATE-TRUTH-001 A slice 2 (ORDER 143): planted cases for the verdict over failing lanes.
set -eu
H=$(cd "$(dirname "$0")" && pwd)
V="$H/gate_verdict.sh"
X="$H/fixtures/gate-truth"
fail=0
check() { # NAME WANT GOT
    if [ "$2" = "$3" ]; then echo "ok   $1: $3"; else echo "FAIL $1: want '$2' got '$3'"; fail=1; fi
}
T=$(printf '\t')
check "all lanes success is PASS" PASS \
    "$(printf 'x86\tsuccess\t-\nguards\tsuccess\t-\n' | "$V" "$X/changed.txt" 1)"
check "a defect lane in the diff is DEFECT" "DEFECT crates/aprender-core/src/loss.rs:42" \
    "$(printf 'x86\tfailure\t%s/defect.log\n' "$X" | "$V" "$X/changed.txt" 1)"
check "infra lane on attempt 1 asks for one re-run" RERUN \
    "$(printf 'x86\tfailure\t%s/infra.log\n' "$X" | "$V" "$X/changed.txt" 1)"
check "infra lane on attempt 2 is INFRA" INFRA \
    "$(printf 'x86\tfailure\t%s/infra.log\n' "$X" | "$V" "$X/changed.txt" 2)"
check "a defect beats an infra lane" "DEFECT crates/aprender-core/src/loss.rs:42" \
    "$(printf 'a\tfailure\t%s/infra.log\nb\tfailure\t%s/defect.log\n' "$X" "$X" | "$V" "$X/changed.txt" 1)"
check "failing lane with no artifact asks for one re-run" RERUN \
    "$(printf 'x86\tfailure\t-\n' | "$V" "$X/changed.txt" 1)"
exit "$fail"
