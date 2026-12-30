#!/usr/bin/env bash
# quick_tier_targets.sh — the target flags of ONE quick-tier nextest call, from the packages it holds (#6898)
#
# THE DEFECT. The quick tier ran every call as `cargo nextest run --lib --tests -p ...`. Cargo refuses `--lib` when
#   no package of the call has a library target: `error: no library targets found in package aprender-present-cli`,
#   rc 101, no junit. A diff that selected a bin-only crate into a call of its own turned main red (85c3a552e,
#   run 43045218074, 2026-11-11) with no test having failed.
#
# THE RULE. A call gets `--lib --tests` when at least one of its packages has a library target, and `--tests` when
#   none has. A library target is one whose `kind` holds lib, rlib, dylib, cdylib, staticlib or proc-macro.
#   So every call that ran before runs with the flags it had, and only the call cargo refused changes.
#   `--tests` alone still runs a bin-only package's unit tests and its integration targets.
#
# NOT SEEN. A package with no test-mode target at all (examples or benches only). `--tests` then selects nothing
#   and nextest decides; no workspace member has that shape today.
#
# OUTPUT. One line: the flags.
#
# USAGE  quick_tier_targets.sh --metadata FILE CRATE...   FILE = `cargo metadata --no-deps --format-version 1`
#        quick_tier_targets.sh --self-test                the case table, on synthetic metadata
#        quick_tier_targets.sh --mutants                  each planted mutant of the rules must turn the table red
#        quick_tier_targets.sh --covers LIST TOKEN...     LIST = `cargo nextest list --message-format json`; print and
#                                                         fail every TOKEN (crate:--lib[:MOD]|--bins|--test:NAME) not in it
# EXIT   0 printed or covered · 1 the table broke, a mutant survived or a token is not covered · 3 caller error
#        (no metadata or usable list, no crate or token, a crate the metadata does not name)
set -euo pipefail

# jq program: $sel = the call's crate names. Prints the flags.
# shellcheck disable=SC2016  # jq source, not shell
JQ='
  ["lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"] as $libkinds
  | [ .packages[] | select(.name as $n | $sel | index([$n]))
      | .targets[] | .kind[] | select(. as $k | $libkinds | index([$k])) ] as $libs
  | if ($libs | length) > 0 then "--lib --tests" else "--tests" end
'

flags() { # flags <metadata> <crate>...
    local meta="$1" missing; shift
    [ "$#" -gt 0 ] || { echo "quick_tier_targets: a call holds at least one crate" >&2; return 3; }
    missing="$(jq -r '[.packages[].name] as $all | $ARGS.positional[] | select(. as $c | $all | index([$c]) | not)' \
        "$meta" --args "$@")" || { echo "quick_tier_targets: cannot read $meta" >&2; return 3; }
    [ -z "$missing" ] || { echo "quick_tier_targets: not in the metadata: $missing" >&2; return 3; }
    jq -r "\$ARGS.positional as \$sel | ${QTT_MUTANT_JQ:-$JQ}" "$meta" --args "$@" || return 3
}

# jq program over a `cargo nextest list --message-format json`: print every target token with no program there.
# Suite ids: `crate` (lib), `crate::bin/NAME`, `crate::NAME` (test). The three crates are left out on purpose.
# NOT SEEN. A `--lib:MOD` token whose module holds no test (feature off): it owes the lib program only.
# shellcheck disable=SC2016  # jq source, not shell
COVERS='
  (."rust-suites" // {}) as $s
  | $ARGS.positional[] as $t
  | select($t | test("^aprender-(gpu|cuda-edge|compute):") | not)
  | ($t | split(":")[0]) as $c
  | $t[($c | length) + 1:] as $want
  | select(
      if $want == "--lib" or ($want | startswith("--lib:")) then $s | has($c)
      elif $want == "--bins" then any($s | keys[]; startswith($c + "::bin/"))
      elif ($want | startswith("--test:")) then $s | has($c + "::" + $want[7:])
      else false end
      | not)
  | $t
'

# A list that can be checked is ONE JSON object whose "rust-suites" is a non-empty object. COVERS alone over an
# empty file prints nothing and exits 0, which reads as "nothing is missing".
USABLE='length == 1 and (.[0] | type == "object" and (."rust-suites" | type == "object" and length > 0))'

covers() { # covers <list.json> <token>...
    local list="$1" missing; shift
    [ "$#" -gt 0 ] || { echo "quick_tier_targets: --covers needs at least one target" >&2; return 3; }
    jq -es "${QTT_MUTANT_USABLE:-$USABLE}" "$list" > /dev/null 2>&1 || { echo "quick_tier_targets: no usable list in $list" >&2; return 3; }
    missing="$(jq -r "${QTT_MUTANT_COVERS:-$COVERS}" "$list" --args "$@")" || { echo "quick_tier_targets: cannot read $list" >&2; return 3; }
    [ -z "$missing" ] && return 0
    printf '%s\n' "$missing"
    printf '::error::counted tree-reader target has no program in the list: %s\n' "${missing//$'\n'/ }" >&2
    return 1
}

mutants() { # each mutant of a rule must turn --self-test red
    local killed=0 survived=0 from to mut m var rule
    local -a C=(
        'select($t | test("^aprender-(gpu|cuda-edge|compute):") | not)@@select(true)'
        '(gpu|cuda-edge|compute):@@(gpu|cuda-edge|compute)'
        'then $s | has($c)@@then true'
        ' or ($want | startswith("--lib:"))@@'
        'startswith($c + "::bin/")@@startswith($c)'
        'then $s | has($c + "::" + $want[7:])@@then any($s | keys[]; endswith("::" + $want[7:]))'
        'else false end@@else true end'
    )
    local -a M=(
        '($libs | length) > 0@@($libs | length) >= 0'
        '($libs | length) > 0@@($libs | length) > 1'
        'then "--lib --tests" else "--tests"@@then "--tests" else "--lib --tests"'
        'else "--tests" end@@else "--lib --tests" end'
        'then "--lib --tests" else@@then "--tests" else'
        'select(.name as $n | $sel | index([$n]))@@select(true)'
        'select(.name as $n | $sel | index([$n]))@@select(.name as $n | $sel | any(. as $s | $n | startswith($s)))'
        '"rlib", @@'
        '"dylib", @@'
        '"cdylib", @@'
        '"staticlib", @@'
        ', "proc-macro"]@@]'
        '["lib", @@['
        '.targets[] | .kind[]@@.targets[0] | .kind[]'
        '.kind[] | select@@.kind[0] | select'
    )
    local -a U=('length == 1 and@@true or') # takes the usable-list check away
    for var in JQ COVERS USABLE; do
        local -n list=M
        if [ "$var" = COVERS ]; then local -n list=C; fi
        if [ "$var" = USABLE ]; then local -n list=U; fi
        rule="${!var}"
        for m in "${list[@]}"; do
            from="${m%%@@*}"; to="${m#*@@}"
            if [[ "$rule" != *"$from"* ]]; then echo "STALE  $from (not in the rule)"; survived=$((survived + 1)); continue; fi
            mut="${rule/"$from"/"$to"}"
            if env "QTT_MUTANT_$var=$mut" bash "$0" --self-test > /dev/null 2>&1; then
                echo "SURVIVED $from -> $to"; survived=$((survived + 1))
            else echo "killed   $from -> $to"; killed=$((killed + 1)); fi
        done
        unset -n list
    done
    echo "quick_tier_targets mutants: $killed killed, $survived survived of $((${#M[@]} + ${#C[@]} + ${#U[@]}))"
    [ "$survived" = 0 ]
}

self_test() {
    local fails=0 rows=0 T
    T="$(mktemp -d)"
    # shellcheck disable=SC2064  # expand T now: it is local to this function
    trap "rm -rf '${T:?}'" EXIT
    # pkg <name> <kind>...   one target per argument; a + joins several kinds on one target
    pkg() {
        local name="$1" k out=""; shift
        for k in "$@"; do out="$out{\"kind\":[\"${k//+/\",\"}\"]},"; done
        printf '{"name":"%s","targets":[%s]}' "$name" "${out%,}"
    }
    printf '{"packages":[%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s]}' \
        "$(pkg libonly lib)" \
        "$(pkg binonly bin)" \
        "$(pkg binonly-lib lib)" \
        "$(pkg bintests bin test test)" \
        "$(pkg binfirst bin lib test)" \
        "$(pkg macros proc-macro)" \
        "$(pkg wasm cdylib+rlib)" \
        "$(pkg ffi staticlib)" \
        "$(pkg plug dylib)" \
        "$(pkg rl rlib)" \
        "$(pkg tools bin bin example bench custom-build)" \
        "$(pkg kindsecond bin+cdylib)" > "$T/m.json"

    check() { # check <name> <want rc> <meta> <want stdout> <crate>...
        local name="$1" want="$2" meta="$3" wantout="$4" got out; shift 4
        rows=$((rows + 1))
        out="$(bash "$0" --metadata "$meta" "$@" 2>/dev/null)" && got=0 || got=$?
        if [ "$got" = "$want" ] && [ "$out" = "$wantout" ]; then echo "ok    $name"
        else echo "BROKE $name (rc $got want $want; got '$out' want '$wantout')"; fails=$((fails + 1)); fi
    }
    check lib_only_keeps_both_flags          0 "$T/m.json" "--lib --tests" libonly
    check bin_only_drops_lib                 0 "$T/m.json" "--tests"       binonly
    check a_name_is_matched_whole_not_prefix 0 "$T/m.json" "--tests"       binonly
    check bin_with_integration_tests_drops   0 "$T/m.json" "--tests"       bintests
    check lib_after_a_bin_target_is_seen     0 "$T/m.json" "--lib --tests" binfirst
    check proc_macro_is_a_library            0 "$T/m.json" "--lib --tests" macros
    check cdylib_rlib_is_a_library           0 "$T/m.json" "--lib --tests" wasm
    check staticlib_is_a_library             0 "$T/m.json" "--lib --tests" ffi
    check dylib_is_a_library                 0 "$T/m.json" "--lib --tests" plug
    check rlib_is_a_library                  0 "$T/m.json" "--lib --tests" rl
    check second_kind_of_a_target_is_seen    0 "$T/m.json" "--lib --tests" kindsecond
    check example_bench_build_are_not_libs   0 "$T/m.json" "--tests"       tools
    check mixed_call_keeps_both_flags        0 "$T/m.json" "--lib --tests" binonly libonly
    check mixed_call_any_order               0 "$T/m.json" "--lib --tests" libonly binonly
    check two_bin_only_crates_drop_lib       0 "$T/m.json" "--tests"       binonly tools
    check unselected_lib_does_not_count      0 "$T/m.json" "--tests"       bintests
    check unknown_crate_is_caller_error      3 "$T/m.json" ""              binonly nope
    check no_crate_is_caller_error           3 "$T/m.json" ""
    check unreadable_metadata_is_error       3 "$T/nope.json" ""           binonly
    # --covers: every counted token has its program in a `nextest list` JSON
    printf '%s' '{"rust-suites":{"a":{"testcases":{"m::sub::t":{},"mx::t":{}}},"a::it":{},"b::bin/b":{},"aa::other":{}}}' > "$T/l.json"
    covers_row() { # covers_row <name> <want rc> <want stdout> <token>...
        local name="$1" want="$2" wantout="$3" got out; shift 3
        rows=$((rows + 1))
        out="$(bash "$0" --covers "$T/l.json" "$@" 2>/dev/null)" && got=0 || got=$?
        if [ "$got" = "$want" ] && [ "$out" = "$wantout" ]; then echo "ok    $name"
        else echo "BROKE $name (rc $got want $want; got '$out' want '$wantout')"; fails=$((fails + 1)); fi
    }
    covers_row every_token_kind_is_found   0 "" a:--lib a:--lib:m a:--lib:m::sub a:--test:it b:--bins
    covers_row missing_test_program_named  1 "a:--test:gone"  a:--lib a:--test:gone
    covers_row test_of_another_crate       1 "aa:--test:it"   aa:--test:it
    covers_row missing_lib_program         1 "b:--lib"        b:--lib
    covers_row missing_bin_program         1 "a:--bins"       a:--bins
    covers_row module_without_its_program  1 "b:--lib:m"      b:--lib:m
    # a module behind a feature that is off has no test today: the token owes its program, not a test
    covers_row module_with_no_test_is_met  0 ""               a:--lib:empty
    covers_row unknown_token_is_red        1 "a:--doc"        a:--doc
    covers_row all_missing_ones_are_named  1 $'x:--lib\ny:--bins' x:--lib y:--bins
    covers_row left_out_crates_not_owed    0 "" aprender-gpu:--lib aprender-cuda-edge:--bins aprender-compute:--test:t
    covers_row only_those_three_left_out   1 "aprender-gpu2:--lib" aprender-gpu2:--lib
    covers_row no_token_is_caller_error    3 ""
    # No usable list is an error, never "nothing is missing". Each row is <name>=<content of the list file>.
    local good='{"rust-suites":{"a":{}}}' u
    for u in empty_file= $'blank_file= \n\t\n' null_document=null empty_object='{}' empty_array='[]' \
        empty_suites='{"rust-suites":{}}' suites_not_an_object='{"rust-suites":["a"]}' two_documents="$good$good"; do
        printf '%s' "${u#*=}" > "$T/l.json"
        covers_row "no_list_${u%%=*}" 3 "" a:--lib
    done
    # The counting step in ci/sections.yml: flags from the tier step's own list, then --covers; never a wide literal.
    # Fails closed: the file must be readable and hold all three lines.
    local sec; sec="$(cd "$(dirname "$0")/../.." && pwd)/ci/sections.yml"
    rows=$((rows + 1))
    if [ -r "$sec" ] \
        && grep -qF -- 'LIST_FLAGS="$(printf '\''%s\n'\'' "${targets[@]}" | grep -vE '\''^aprender-(gpu|cuda-edge|compute):'\'' | tr '\''\n'\'' '\'' '\'' | bash scripts/ci_test_tier.sh --build-flags)"' "$sec" \
        && grep -qF -- 'cargo nextest list --profile ci $LIST_FLAGS -E ' "$sec" \
        && grep -qF -- 'bash scripts/ci/quick_tier_targets.sh --covers "$sig/quick-tree.list.json" "${targets[@]}"' "$sec" \
        && ! grep -qE -- 'nextest list [^|]*\$LIST_FLAGS[^|]*--(lib|tests)|nextest list [^|]*--(lib|tests)[^|]*\$LIST_FLAGS' "$sec"; then
        echo "ok    tree_list_builds_what_it_counts_and_is_checked"
    else
        echo "BROKE tree_list_builds_what_it_counts_and_is_checked (ci/sections.yml unreadable, or its tree-reader list is not built from the targets and checked by --covers)"; fails=$((fails + 1))
    fi
    echo "quick_tier_targets self-test: $((rows - fails)) ok, $fails broke"
    [ "$fails" = 0 ]
}

main() {
    [ "${1:-}" = --self-test ] && { self_test; return; }
    [ "${1:-}" = --mutants ] && { mutants; return; }
    [ "${1:-}" = --covers ] && [ -n "${2:-}" ] && { shift; covers "$@"; return; }
    [ "${1:-}" = --metadata ] && [ -n "${2:-}" ] || { echo "usage: $0 --metadata FILE CRATE... | --self-test | --mutants" >&2; exit 3; }
    local meta="$2"; shift 2
    [ -r "$meta" ] || { echo "quick_tier_targets: cannot read $meta" >&2; exit 3; }
    flags "$meta" "$@"
}

main "$@"
