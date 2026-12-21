#!/usr/bin/env bash
# ptx_contract_ratchet.sh — Shrink-only ratchet for #[contract(...)] annotations on PTX kernel files
# under crates/aprender-gpu/src/kernels/ (PV-PTX-LEAN-SYNERGY-001).
# Scope: statically scans non-test .rs files (excluding mod.rs, tests/, *_test.rs, *_tests.rs) for
# non-comment, non-double-quoted #[contract( or #[aprender_contracts_macros::contract( attributes
# against the integer ceiling in scripts/ci/ptx_contract_unannotated_max.txt. Raw strings r#"..."#
# and proc-macro expansion are out of scope (disclosed).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

has_contract_attr() {
    tr '\r' '\n' < "$1" | LC_ALL=C awk '
        BEGIN { depth = 0; in_str = 0; found = 0 }
        {
            s = $0; gsub(/\xef\xbb\xbf/, "", s); n = length(s); out = ""; i = 1
            while (i <= n) {
                c = substr(s, i, 1); c2 = (i < n) ? substr(s, i, 2) : ""
                if (depth > 0) {
                    if (c2 == "/*") { depth++; i += 2; continue }
                    if (c2 == "*/") { depth--; i += 2; out = out " "; continue }
                    i++; continue
                }
                if (in_str) {
                    if (c == "\\") { i += 2; continue }
                    if (c == "\"") { in_str = 0 }
                    i++; continue
                }
                if (c2 == "//") { break }
                if (c2 == "/*") { depth++; i += 2; continue }
                if (substr(s, i, 3) == "\x27\"\x27") { i += 3; continue }
                if (c == "\"") { in_str = 1; i++; continue }
                out = out c; i++
            }
            if (out ~ /(^|[^[:alnum:]_])#\[[[:space:]]*(aprender_contracts_macros::)?contract[[:space:]]*\(/) { found = 1; exit 0 }
        }
        END { exit(found ? 0 : 1) }
    '
}

parse_ceiling() {
    tr '\r' '\n' < "$1" | LC_ALL=C awk '
        /^[[:space:]]*($|#)/ { next }
        {
            cnt++
            if (cnt > 1 || $0 !~ /^(0|[1-9][0-9]{0,5})$/) { bad = 1; exit 1 }
            val = $0
        }
        END { if (bad || cnt != 1) { exit 1 }; print val }
    '
}

check_root() {
    local root="$1" kernels_dir max_file max_allowed syms list_tmp f total=0 annotated=0 unannotated=0
    kernels_dir="${root}/crates/aprender-gpu/src/kernels"
    max_file="${root}/scripts/ci/ptx_contract_unannotated_max.txt"
    [ -d "$kernels_dir" ] && [ ! -L "$kernels_dir" ] || { printf 'FAIL ptx-ratchet: missing or symlinked kernels dir %s\n' "$kernels_dir" >&2; return 1; }
    syms="$(find "$kernels_dir" -type l)"
    [ -z "$syms" ] || { printf 'FAIL ptx-ratchet: symlinks forbidden under %s: %s\n' "$kernels_dir" "$syms" >&2; return 1; }
    [ -f "$max_file" ] && [ -r "$max_file" ] && [ ! -L "$max_file" ] || { printf 'FAIL ptx-ratchet: missing or symlinked ceiling %s\n' "$max_file" >&2; return 1; }
    max_allowed="$(parse_ceiling "$max_file")" || { printf 'FAIL ptx-ratchet: malformed ceiling in %s\n' "$max_file" >&2; return 1; }
    list_tmp="$(mktemp "${TMPDIR:-/var/tmp}/ptx-ratchet-list.XXXXXX")"
    trap 'unlink "${list_tmp:-}" 2>/dev/null || true' RETURN
    find "$kernels_dir" -type f -name '*.rs' ! -path '*/tests/*' ! -name 'mod.rs' ! -name '*_test.rs' ! -name '*_tests.rs' | LC_ALL=C sort > "$list_tmp"
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        total=$((total + 1))
        local hrc=0; has_contract_attr "$f" || hrc=$?
        if [ "$hrc" -eq 0 ]; then annotated=$((annotated + 1))
        elif [ "$hrc" -eq 1 ]; then unannotated=$((unannotated + 1))
        else printf 'FAIL ptx-ratchet: scan error on %s (rc=%s)\n' "$f" "$hrc" >&2; return 1; fi
    done < "$list_tmp"
    [ "$total" -gt 0 ] || { printf 'FAIL ptx-ratchet: anti-vacuity: 0 kernel files under %s\n' "$kernels_dir" >&2; return 1; }
    if [ "$unannotated" -gt "$max_allowed" ]; then
        printf 'FAIL ptx-ratchet: unannotated kernel count %s exceeds ceiling %s (%s/%s annotated)\n' "$unannotated" "$max_allowed" "$annotated" "$total" >&2
        return 1
    fi
    printf 'PASS: ptx-contract-ratchet (%s/%s annotated, %s/%s unannotated ceiling)\n' "$annotated" "$total" "$unannotated" "$max_allowed"
}

self_test() {
    local td fails=0 n=0
    td="$(mktemp -d "${TMPDIR:-/var/tmp}/ptx-ratchet-st.XXXXXX")"
    trap 'rm -rf "${td:?}"' RETURN
    assert_row() {
        local want="$1" pat="$2" label="$3" rc=0 out=""; shift 3; n=$((n + 1))
        out="$(bash "$0" "$@" 2>&1)" || rc=$?
        if [ "$rc" -eq "$want" ] && [ -n "$pat" ] && [[ $out == *"$pat"* ]]; then printf 'ok   row %s (rc=%s) %s\n' "$n" "$rc" "$label"
        else printf 'FAIL row %s (rc=%s want=%s pat=%s) %s :: %s\n' "$n" "$rc" "$want" "$pat" "$label" "$out" >&2; fails=1; fi
    }
    mk_case() {
        local d="$td/$1" max="$2" body="$3"
        install -d "$d/crates/aprender-gpu/src/kernels" "$d/scripts/ci"
        printf '# ceiling\n%s\n' "$max" > "$d/scripts/ci/ptx_contract_unannotated_max.txt"
        printf '%b' "$body" > "$d/crates/aprender-gpu/src/kernels/k.rs"
    }
    mk_case clean0 0 '#[contract("ptx-codegen-safety-v1", equation = "target_directive_present")]\npub fn k() {}\n'; assert_row 0 "1/1 annotated, 0/0 unannotated ceiling" "clean annotated kernel max=0" --_internal-test "$td/clean0"
    mk_case mixed 1 '#[contract("c")]\npub fn a() {}\n'; printf 'pub fn b() {}\n' > "$td/mixed/crates/aprender-gpu/src/kernels/b.rs"; assert_row 0 "1/2 annotated, 1/1 unannotated ceiling" "1 annotated + 1 unannotated max=1" --_internal-test "$td/mixed"
    printf 'pub fn c() {}\n' > "$td/mixed/crates/aprender-gpu/src/kernels/c.rs"; assert_row 1 "exceeds ceiling" "2 unannotated exceeds max=1" --_internal-test "$td/mixed"
    mk_case qual 0 '#[aprender_contracts_macros::contract("c")]\npub fn k() {}\n'; assert_row 0 "1/1 annotated" "path-qualified contract attr" --_internal-test "$td/qual"
    mk_case ws 0 '#[ contract ( "c" ) ]\npub fn k() {}\n'; assert_row 0 "1/1 annotated" "whitespace-padded contract attr" --_internal-test "$td/ws"
    mk_case afterbc 0 '/* ok */ #[contract("c")]\npub fn k() {}\n'; assert_row 0 "1/1 annotated" "contract attr after block comment" --_internal-test "$td/afterbc"
    mk_case linec 0 '// #[contract("c")]\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "line-commented contract ignored" --_internal-test "$td/linec"
    mk_case blockc 0 '/* #[contract("c")] */\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "block-commented contract ignored" --_internal-test "$td/blockc"
    mk_case nestbc 0 '/* a /* b */ #[contract("c")] */\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "nested block-commented contract ignored" --_internal-test "$td/nestbc"
    mk_case strlit 0 'const S: &str = "#[contract(\"c\")]";\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "string-literal contract ignored" --_internal-test "$td/strlit"
    mk_case escstr 0 'const S: &str = "a\\"#[contract(\\"c\\")]";\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "escaped-quote string contract ignored" --_internal-test "$td/escstr"
    mk_case charq 0 "const Q: char = '\"';\n#[contract(\"c\")]\npub fn k() {}\n"; assert_row 0 "1/1 annotated" "char quote literal before contract passes" --_internal-test "$td/charq"; mk_case myattr 0 '#[my_contract("c")]\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "non-contract attr #[my_contract] ignored" --_internal-test "$td/myattr"; mk_case crline 0 '// cmt\r#[contract("c")]\rpub fn k() {}\r'; assert_row 0 "1/1 annotated" "CR-only line ending before contract passes" --_internal-test "$td/crline"; mk_case nested 0 '#[contract("c")]\npub fn k() {}\n'; install -d "$td/nested/crates/aprender-gpu/src/kernels/sub"; printf 'pub fn s() {}\n' > "$td/nested/crates/aprender-gpu/src/kernels/sub/s.rs"; assert_row 1 "exceeds ceiling" "recursive subdir kernel scanned" --_internal-test "$td/nested"
    mk_case excl 0 '#[contract("c")]\npub fn k() {}\n'; install -d "$td/excl/crates/aprender-gpu/src/kernels/tests"; printf 'pub fn m() {}\n' > "$td/excl/crates/aprender-gpu/src/kernels/mod.rs"; printf 'fn t() {}\n' > "$td/excl/crates/aprender-gpu/src/kernels/tests/t.rs"; printf 'fn t() {}\n' > "$td/excl/crates/aprender-gpu/src/kernels/k_test.rs"; printf 'fn t() {}\n' > "$td/excl/crates/aprender-gpu/src/kernels/k_tests.rs"; assert_row 0 "1/1 annotated" "mod.rs/tests/*_test.rs/*_tests.rs excluded" --_internal-test "$td/excl"
    install -d "$td/empty/crates/aprender-gpu/src/kernels/tests" "$td/empty/scripts/ci"; printf '0\n' > "$td/empty/scripts/ci/ptx_contract_unannotated_max.txt"; printf 'pub mod a;\n' > "$td/empty/crates/aprender-gpu/src/kernels/mod.rs"; printf 'fn t() {}\n' > "$td/empty/crates/aprender-gpu/src/kernels/tests/t.rs"; assert_row 1 "anti-vacuity: 0 kernel files" "0 kernel files fails anti-vacuity" --_internal-test "$td/empty"
    install -d "$td/nodir/scripts/ci"; printf '0\n' > "$td/nodir/scripts/ci/ptx_contract_unannotated_max.txt"; assert_row 1 "missing or symlinked kernels dir" "missing kernels dir fails" --_internal-test "$td/nodir"
    install -d "$td/symdir/crates/aprender-gpu/src" "$td/symdir/scripts/ci"; printf '0\n' > "$td/symdir/scripts/ci/ptx_contract_unannotated_max.txt"; ln -s "$td/clean0/crates/aprender-gpu/src/kernels" "$td/symdir/crates/aprender-gpu/src/kernels"; assert_row 1 "missing or symlinked kernels dir" "symlinked kernels dir fails" --_internal-test "$td/symdir"
    mk_case symf 0 '#[contract("c")]\n'; ln -s "$td/clean0/crates/aprender-gpu/src/kernels/k.rs" "$td/symf/crates/aprender-gpu/src/kernels/link.rs"; assert_row 1 "symlinks forbidden" "symlinked kernel file fails" --_internal-test "$td/symf"
    install -d "$td/nomax/crates/aprender-gpu/src/kernels"; printf '#[contract("c")]\n' > "$td/nomax/crates/aprender-gpu/src/kernels/k.rs"; assert_row 1 "missing or symlinked ceiling" "missing ceiling fails" --_internal-test "$td/nomax"
    mk_case symmax 0 '#[contract("c")]\n'; unlink "$td/symmax/scripts/ci/ptx_contract_unannotated_max.txt"; ln -s "$td/clean0/scripts/ci/ptx_contract_unannotated_max.txt" "$td/symmax/scripts/ci/ptx_contract_unannotated_max.txt"; assert_row 1 "missing or symlinked ceiling" "symlinked ceiling fails" --_internal-test "$td/symmax"
    mk_case badmax0 '# comment only' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "comment-only ceiling fails" --_internal-test "$td/badmax0"
    mk_case badmax2 $'0\n1' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "two-line ceiling fails" --_internal-test "$td/badmax2"
    mk_case badmaxlz '01' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "leading-zero ceiling fails" --_internal-test "$td/badmaxlz"
    mk_case badmaxna 'abc' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "non-numeric ceiling fails" --_internal-test "$td/badmaxna"; mk_case badmaxbig '1000000' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "oversized 7-digit ceiling fails" --_internal-test "$td/badmaxbig"
    assert_row 2 "usage:" "--self-test extra arg returns rc=2" --self-test extra; assert_row 2 "usage:" "--_internal-test missing arg returns rc=2" --_internal-test; assert_row 2 "usage:" "empty arg returns rc=2" ""; assert_row 2 "usage:" "unknown arg returns rc=2" --unknown
    assert_row 0 "PASS: ptx-contract-ratchet" "default no-arg dispatch passes on live repo"
    install -d "$td/defbad/scripts/ci" "$td/defbad/crates/aprender-gpu/src/kernels"; install -m 755 "$0" "$td/defbad/scripts/ci/ptx_contract_ratchet.sh"; printf '0\n' > "$td/defbad/scripts/ci/ptx_contract_unannotated_max.txt"; printf 'pub fn bad() {}\n' > "$td/defbad/crates/aprender-gpu/src/kernels/bad.rs"; n=$((n + 1)); local drc=0 dout=""; dout="$(bash "$td/defbad/scripts/ci/ptx_contract_ratchet.sh" 2>&1)" || drc=$?; [ "$drc" -eq 1 ] && [[ $dout == *"exceeds ceiling"* ]] && printf 'ok   row %s (rc=%s) default dispatch fails on violating tree\n' "$n" "$drc" || { printf 'FAIL row %s default-bad :: %s\n' "$n" "$dout" >&2; fails=1; }
    [ "$n" -eq 33 ] && [ "$fails" -eq 0 ] || { printf 'SELF-TEST FAILED (n=%s fails=%s)\n' "$n" "$fails" >&2; return 1; }
    printf 'SELF-TEST PASS (%s/%s)\n' "$n" "$n"
}

case "${1:-}" in
    --self-test) [ "$#" -eq 1 ] || { printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2; }; self_test ;;
    --_internal-test) [ "$#" -eq 2 ] || { printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2; }; check_root "$2" ;;
    "") [ "$#" -eq 0 ] || { printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2; }; check_root "$ROOT" ;;
    *) printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2 ;;
esac
