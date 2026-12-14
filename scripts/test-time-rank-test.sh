#!/usr/bin/env bash
# test-time-rank-test.sh — deterministic fixture & RED-mutation tests for test-time-rank.sh (#8485).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUT="$HERE/test-time-rank.sh"; FIX="$HERE/fixtures/test-time-rank"
TMP="$(mktemp -d)"; trap 'rm -rf "${TMP:?}"' EXIT
fail() { printf 'FAIL: %s\n' "$1" >&2; exit 1; }

verify_conforming() {
    local sut="$1" out
    out="$(bash "$sut" "$FIX/conforming.xml")" || return 1
    grep -qxF $'1\t46.900\talpha::lib\tt_slow1' <<< "$out" || return 1
    grep -qxF $'20\t1.500\tbeta::it\tb_17' <<< "$out" || return 1
    grep -qxF $'50\t0.200\tbeta::it\tb_46' <<< "$out" || return 1
    if grep -q '^51	' <<< "$out"; then return 1; fi
    grep -qxF 'executed_count: 55' <<< "$out" || return 1
    grep -qxF 'total_seconds: 100.000' <<< "$out" || return 1
    grep -qxF 'top20_seconds: 88.400' <<< "$out" || return 1
    grep -qxF 'top20_share_pct: 88.40%' <<< "$out" || return 1
}

verify_conforming "$SUT" || fail "conforming.xml check failed"
printf 'ok    conforming.xml top-50/sum/count/top20-share\n'

multi_out="$(bash "$SUT" "$FIX/conforming.xml" "$FIX/extra.xml")"
grep -qxF $'2\t20.000\tgamma::lib\tg_1' <<< "$multi_out" || fail "multi-file rank 2 mismatch"
grep -qxF 'executed_count: 58' <<< "$multi_out" || fail "multi-file count mismatch"
grep -qxF 'total_seconds: 121.500' <<< "$multi_out" || fail "multi-file sum mismatch"
grep -qxF 'top20_share_pct: 87.98%' <<< "$multi_out" || fail "multi-file top20 share mismatch"
printf 'ok    multi-file aggregation\n'

expect_not_measured() {
    local label="$1" out="" rc=0; shift
    out="$(bash "$SUT" "$@" 2>&1)" || rc=$?
    [ "$rc" -eq 2 ] || fail "$label expected exit 2, got $rc"
    grep -q 'not_measured' <<< "$out" || fail "$label missing not_measured: $out"
    if [ "$#" -gt 0 ]; then
        local last="${!#}"
        grep -qF "$last" <<< "$out" || fail "$label missing filename $last: $out"
    fi
    printf 'ok    %s -> exit 2 + not_measured\n' "$label"
}

printf 'not xml at all\n' > "$TMP/text.xml"
expect_not_measured "no args"
expect_not_measured "missing file" "$TMP/does_not_exist.xml"
expect_not_measured "empty.xml" "$FIX/empty.xml"
expect_not_measured "malformed.xml" "$FIX/malformed.xml"
expect_not_measured "plain text" "$TMP/text.xml"
expect_not_measured "good + malformed" "$FIX/conforming.xml" "$FIX/malformed.xml"

run_mutant() {
    local name="$1" find_s="$2" repl_s="$3" m="$TMP/mut_${1}.sh"
    sed "s|$find_s|$repl_s|" "$SUT" > "$m"
    if cmp -s "$SUT" "$m"; then fail "mutant $name produced no diff"; fi
    if verify_conforming "$m" >/dev/null 2>&1; then fail "mutant $name went GREEN"; fi
    printf 'ok    mutant %s went RED\n' "$name"
}

run_mutant "broken_sort"  "-k1,1nr"    "-k1,1n"
run_mutant "broken_sum"   "tot += t"   "tot += 1"
run_mutant "broken_count" "cnt++"      "cnt += 2"
printf 'PASS  test-time-rank-test\n'
