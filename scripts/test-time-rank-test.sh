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
        grep -qF -- "$last" <<< "$out" || fail "$label missing filename $last: $out"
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
expect_not_measured "dash option" -

cat > "$TMP/quoted.xml" <<'XML'
<testsuite description="name='fake'" name="real_suite">
  <testcase name="check time=0" classname="c"/>
  <testcase name="check time='99'" classname="c" time="1.0"/>
  <testcase classname="foo name='bar'" name="real" time="2.0"/>
</testsuite>
XML
q_out="$(bash "$SUT" "$TMP/quoted.xml")"
grep -qxF $'1\t2.000\treal_suite\treal' <<< "$q_out" || fail "quoted attr name mismatch"
grep -qxF $'2\t1.000\treal_suite\tcheck time=\x2799\x27' <<< "$q_out" || fail "quoted attr time mismatch"
grep -qxF $'3\t0.000\treal_suite\tcheck time=0' <<< "$q_out" || fail "quoted attr missing-time mismatch"
grep -qxF 'total_seconds: 3.000' <<< "$q_out" || fail "quoted attr total mismatch"
printf 'ok    quote-aware attribute parsing\n'

mkdir -p "$TMP/a=1"; cp "$FIX/extra.xml" "$TMP/foo=bar.xml"; cp "$FIX/extra.xml" "$TMP/a=1/junit.xml"; cp "$FIX/extra.xml" "$TMP/-"
eq_out="$(cd "$TMP" && timeout 5 bash "$SUT" "foo=bar.xml" "a=1/junit.xml")" || fail "relative = filename failed"
grep -qxF 'executed_count: 6' <<< "$eq_out" || fail "relative = filename count mismatch"
dash_out="$(cd "$TMP" && timeout 5 bash "$SUT" -- -)" || fail "literal - filename failed"
grep -qxF 'executed_count: 3' <<< "$dash_out" || fail "literal - filename count mismatch"
printf 'ok    relative = and -- - filenames\n'

printf '<?xml version="1.0"?>GARBAGE<testsuite name="s"><testcase name="a" time="1.5"/></testsuite>\n' > "$TMP/pre-pi.xml"
printf '<!-- c -->GARBAGE<testsuite name="s"><testcase name="a" time="1.5"/></testsuite>\n' > "$TMP/pre-cm.xml"
printf '<testsuite name="s"><testcase name="a" time="1.5"/></testsuite><!-- c -->GARBAGE\n' > "$TMP/post-cm.xml"
expect_not_measured "pre-root after pi" "$TMP/pre-pi.xml"
expect_not_measured "pre-root after comment" "$TMP/pre-cm.xml"
expect_not_measured "post-root after comment" "$TMP/post-cm.xml"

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
