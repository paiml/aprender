#!/bin/sh
# GATE-TRUTH-001 A planted-fixture test: one fixture per state, each must print exactly that state, and nothing else.
set -eu
H=$(cd "$(dirname "$0")" && pwd)
C="$H/gate_truth.sh"
X="$H/fixtures/gate-truth"
fail=0
check() { # NAME WANT GOT
    if [ "$2" = "$3" ]; then echo "ok   $1: $3"; else echo "FAIL $1: want '$2' got '$3'"; fail=1; fi
}
check "pass on success" PASS "$("$C" success)"
check "defect names file:line in the diff" "DEFECT crates/aprender-core/src/loss.rs:42" \
    "$("$C" failure "$X/defect.log" "$X/changed.txt")"
check "infra red: runner lost" INFRA "$("$C" failure "$X/infra.log" "$X/changed.txt")"
check "failure naming a file outside the diff is INFRA" INFRA "$("$C" failure "$X/foreign.log" "$X/changed.txt")"
check "cancelled is INFRA" INFRA "$("$C" cancelled "$X/defect.log" "$X/changed.txt")"
check "missing result is INFRA" INFRA "$("$C" missing)"
check "skipped is INFRA" INFRA "$("$C" skipped)"
check "failure with no log is INFRA" INFRA "$("$C" failure)"
check "rustc --> path:line:col in the diff is DEFECT" "DEFECT crates/aprender-core/src/loss.rs:42" \
    "$("$C" failure "$X/defect.log" "$X/changed.txt")"
check "panicked at path:line:col in the diff is DEFECT" "DEFECT crates/aprender-core/src/loss.rs:43" \
    "$("$C" failure "$X/panic.log" "$X/changed.txt")"
check "panic outside every changed hunk is INFRA" INFRA "$("$C" failure "$X/panic-outside-hunk.log" "$X/changed.txt")"
exit "$fail"
