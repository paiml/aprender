#!/usr/bin/env bash
# ptx_contract_ratchet.sh — Unannotated-file ceiling gate for #[contract(...)] on PTX kernel files
# under crates/aprender-gpu/src/kernels/ (PV-PTX-LEAN-SYNERGY-001).
# Scope: statically scans ALL .rs files under crates/aprender-gpu/src/kernels/ (zero path exclusions;
# forbids non-.rs files, include!(, and escaping #[path]) for non-comment, non-string, non-#[cfg(*test*)]
# #[contract( or #[aprender_contracts_macros::contract( attributes against ptx_contract_unannotated_max.txt.
# Disclosed limitations: ceiling monotonicity is enforced via PR review on the ceiling file (not base-ref
# git diff); file-level attribute presence only (no Rust AST item attachment or proc-macro expansion).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

has_contract_attr() {
    LC_ALL=C awk '
        BEGIN { depth = 0; in_str = 0; raw_h = -1; full_out = ""; full_raw = "" }
        {
            s = $0; sub(/\r$/, "", s); gsub(/\xef\xbb\xbf/, "", s); n = length(s); out = ""; raw_out = ""; i = 1
            while (i <= n) {
                c = substr(s, i, 1); c2 = (i < n) ? substr(s, i, 2) : ""
                if (depth > 0) {
                    if (c2 == "/*") { depth++; i += 2; continue }
                    if (c2 == "*/") { depth--; i += 2; out = out " "; raw_out = raw_out " "; continue }
                    i++; continue
                }
                if (raw_h >= 0) {
                    if (c == "\"") {
                        ok = 1; for (k = 1; k <= raw_h; k++) { if (substr(s, i + k, 1) != "#") { ok = 0; break } }
                        if (ok) { i += 1 + raw_h; raw_h = -1; continue }
                    }
                    i++; continue
                }
                if (in_str) {
                    raw_out = raw_out c
                    if (c == "\\") { raw_out = raw_out substr(s, i + 1, 1); i += 2; continue }
                    if (c == "\"") { in_str = 0 }
                    i++; continue
                }
                if (c2 == "//") { break }
                if (c2 == "/*") { depth++; i += 2; continue }
                if ((c == "r" || c2 == "br" || c2 == "cr") && (i == 1 || substr(s, i - 1, 1) !~ /[[:alnum:]_]/)) {
                    j = i + ((c2 == "br" || c2 == "cr") ? 2 : 1); h = 0
                    while (j <= n && substr(s, j, 1) == "#") { h++; j++ }
                    if (j <= n && substr(s, j, 1) == "\"") { raw_h = h; i = j + 1; continue }
                }
                if (c == "\x27") {
                    if (i + 3 <= n && substr(s, i + 1, 1) == "\\" && substr(s, i + 3, 1) == "\x27") { i += 4; continue }
                    if (i + 2 <= n && substr(s, i + 1, 1) != "\\" && substr(s, i + 2, 1) == "\x27") { i += 3; continue }
                }
                if (c == "\"") { in_str = 1; raw_out = raw_out c; i++; continue }
                out = out c; raw_out = raw_out c; i++
            }
            full_out = full_out "\n" out; full_raw = full_raw " " raw_out
        }
        END {
            if (full_out ~ /(^|[^[:alnum:]_])include[[:space:]]*![[:space:]]*[\(\{\[]/) { exit 3 }
            chk = full_raw; if (chk ~ /#[[:space:]]*\[[^]]*path[[:space:]]*=[[:space:]]*"[^"]*\.\.[^"]*"/) { exit 3 }
            gsub(/#[[:space:]]*\[[[:space:]]*path[[:space:]]*=[[:space:]]*"[A-Za-z0-9_.-]+\.rs"[[:space:]]*\]/, "", chk)
            if (chk ~ /#[[:space:]]*\[[^]]*path[[:space:]]*=/) { exit 3 }
            co = full_out; gsub(/#[[:space:]]*\[[[:space:]]*path[[:space:]]*=[[:space:]]*\]/, "", co); if (co ~ /#[[:space:]]*\[[^]]*path[[:space:]]*=/) { exit 3 }
            cfg_p = 0; cfg_d = 0; p_d = 0; found = 0; fl = length(full_out); pos = 1
            while (pos <= fl) {
                ch = substr(full_out, pos, 1)
                if (ch == "#") {
                    k = pos + 1; is_in = 0; while (k <= fl && substr(full_out, k, 1) ~ /[[:space:]]/) { k++ }
                    if (k <= fl && substr(full_out, k, 1) == "!") { is_in = 1; k++; while (k <= fl && substr(full_out, k, 1) ~ /[[:space:]]/) { k++ } }
                    if (k <= fl && substr(full_out, k, 1) == "[") {
                        bd = 1; a = ""; k++
                        while (k <= fl && bd > 0) { ac = substr(full_out, k, 1); if (ac == "[") { bd++ } else if (ac == "]") { bd-- }; if (bd > 0) { a = a ac }; k++ }
                        gsub(/^[[:space:]]+|[[:space:]]+$/, "", a)
                        if (a ~ /(^|::)[A-Za-z0-9_]*test([[:space:]]*\(.*\))?$/ || (a ~ /^cfg[[:space:]]*\(/ && (a ~ /any[[:space:]]*\([[:space:]]*\)/ || (a ~ /(^|[^[:alnum:]_])test([^[:alnum:]_]|$)/ && a !~ /^cfg[[:space:]]*\([[:space:]]*not[[:space:]]*\([[:space:]]*test[[:space:]]*\)[[:space:]]*\)$/)))) { if (is_in && cfg_d == 0) { exit 1 }; cfg_p = 1 }
                        else if (!is_in && cfg_p == 0 && cfg_d == 0 && a ~ /^(aprender_contracts_macros::)?contract[[:space:]]*\(/) { found = 1 }
                        pos = k; continue
                    }
                }
                if (cfg_p || cfg_d > 0) {
                    if (ch == "(" || ch == "[") { p_d++ }
                    else if ((ch == ")" || ch == "]") && p_d > 0) { p_d-- }
                    else if (ch == "{" && p_d == 0) { cfg_d++; cfg_p = 0 }
                    else if (ch == "}" && p_d == 0 && cfg_d > 0) { cfg_d-- }
                    else if (ch == ";" && cfg_d == 0 && p_d == 0) { cfg_p = 0 }
                }
                pos++
            }
            exit(found ? 0 : 1)
        }
    ' "$1"
}

parse_ceiling() {
    LC_ALL=C awk '
        {
            nl = split($0, lines, /\r/)
            for (li = 1; li <= nl; li++) {
                ln = lines[li]
                if (ln ~ /^[[:space:]]*($|#)/) { continue }
                cnt++
                if (cnt > 1 || ln !~ /^(0|[1-9][0-9]{0,5})$/) { bad = 1; exit 1 }
                val = ln
            }
        }
        END { if (bad || cnt != 1) { exit 1 }; print val }
    ' "$1"
}

check_root() {
    local root="$1" kernels_dir max_file max_allowed syms nonrs list_tmp f p total=0 annotated=0 unannotated=0 hrc=0
    kernels_dir="${root}/crates/aprender-gpu/src/kernels"
    max_file="${root}/scripts/ci/ptx_contract_unannotated_max.txt"
    for p in "$root/crates" "$root/crates/aprender-gpu" "$root/crates/aprender-gpu/src" "$kernels_dir" "$root/scripts" "$root/scripts/ci" "$max_file"; do
        [ ! -L "$p" ] || { printf 'FAIL ptx-ratchet: symlinks forbidden (%s)\n' "$p" >&2; return 1; }
    done
    [ -d "$kernels_dir" ] || { printf 'FAIL ptx-ratchet: missing or symlinked kernels dir %s\n' "$kernels_dir" >&2; return 1; }
    syms="$(find "$kernels_dir" -type l)"
    [ -z "$syms" ] || { printf 'FAIL ptx-ratchet: symlinks forbidden under %s: %s\n' "$kernels_dir" "$syms" >&2; return 1; }
    nonrs="$(find "$kernels_dir" -type f ! -name '*.rs')"
    [ -z "$nonrs" ] || { printf 'FAIL ptx-ratchet: non-.rs file forbidden under %s: %s\n' "$kernels_dir" "$nonrs" >&2; return 1; }
    [ -f "$max_file" ] && [ -r "$max_file" ] || { printf 'FAIL ptx-ratchet: missing or symlinked ceiling %s\n' "$max_file" >&2; return 1; }
    max_allowed="$(parse_ceiling "$max_file")" || { printf 'FAIL ptx-ratchet: malformed ceiling in %s\n' "$max_file" >&2; return 1; }
    list_tmp="$(mktemp "${TMPDIR:-/var/tmp}/ptx-ratchet-list.XXXXXX")"
    trap 'unlink "${list_tmp:-}" 2>/dev/null || true' RETURN
    find "$kernels_dir" -type f -name '*.rs' | LC_ALL=C sort > "$list_tmp"
    while IFS= read -r f; do
        [ -n "$f" ] || continue; total=$((total + 1)); hrc=0; has_contract_attr "$f" || hrc=$?
        if [ "$hrc" -eq 0 ]; then annotated=$((annotated + 1))
        elif [ "$hrc" -eq 1 ]; then unannotated=$((unannotated + 1))
        elif [ "$hrc" -eq 3 ]; then printf 'FAIL ptx-ratchet: include!/escaping #[path] forbidden in %s\n' "$f" >&2; return 1
        else printf 'FAIL ptx-ratchet: scan error on %s (rc=%s)\n' "$f" "$hrc" >&2; return 1; fi
    done < "$list_tmp"
    [ "$total" -gt 0 ] || { printf 'FAIL ptx-ratchet: anti-vacuity: 0 kernel files under %s\n' "$kernels_dir" >&2; return 1; }
    if [ "$unannotated" -gt "$max_allowed" ]; then
        printf 'FAIL ptx-ratchet: unannotated kernel count %s exceeds ceiling %s (%s/%s annotated)\n' "$unannotated" "$max_allowed" "$annotated" "$total" >&2; return 1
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
    mk_case qual 0 '#[aprender_contracts_macros::contract("c")]\npub fn k() {}\n'; assert_row 0 "1/1 annotated" "path-qualified contract attr" --_internal-test "$td/qual"; mk_case ws 0 '#[ contract ( "c" ) ]\npub fn k() {}\n'; assert_row 0 "1/1 annotated" "whitespace-padded contract attr" --_internal-test "$td/ws"; mk_case afterbc 0 '/* ok */ #[contract("c")]\npub fn k() {}\n'; assert_row 0 "1/1 annotated" "contract attr after block comment" --_internal-test "$td/afterbc"
    mk_case linec 0 '// #[contract("c")]\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "line-commented contract ignored" --_internal-test "$td/linec"; mk_case blockc 0 '/* #[contract("c")] */\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "block-commented contract ignored" --_internal-test "$td/blockc"; mk_case nestbc 0 '/* a /* b */ #[contract("c")] */\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "nested block-commented contract ignored" --_internal-test "$td/nestbc"
    mk_case strlit 0 'const S: &str = "#[contract(\"c\")]";\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "string-literal contract ignored" --_internal-test "$td/strlit"; mk_case escstr 0 'const S: &str = "a\\"#[contract(\\"c\\")]";\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "escaped-quote string contract ignored" --_internal-test "$td/escstr"
    mk_case rawstr 0 'const R: &str = r#"" #[contract("c")]"#;\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "raw string contract ignored" --_internal-test "$td/rawstr"; mk_case rawcstr 0 'const R: &CStr = cr#"" #[contract("c")]"#;\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "raw C-string cr# contract ignored" --_internal-test "$td/rawcstr"; mk_case rawml 0 'const R: &str = r#"\n#[contract("c")]\n"#;\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "multiline raw string contract ignored" --_internal-test "$td/rawml"
    mk_case charq 0 "const Q: char = '\"';\n#[contract(\"c\")]\npub fn k() {}\n"; assert_row 0 "1/1 annotated" "char quote literal before contract passes" --_internal-test "$td/charq"; mk_case esccharq 0 'const Q: char = '\''\"'\'';\nconst S: &str = "#[contract(\"x\")]";\n'; assert_row 1 "exceeds ceiling" "escaped char quote does not desync string scanner" --_internal-test "$td/esccharq"; mk_case eolcharq 0 'const Q: char = '\''\"'\''\n#[contract("c")]\npub fn k() {}\n'; assert_row 0 "1/1 annotated" "escaped char quote at EOL passes" --_internal-test "$td/eolcharq"
    mk_case cfgtest 0 'pub fn bad() {}\n#[cfg(test)]\nmod t {\n  #[contract("c")]\n  fn f() {}\n}\n'; assert_row 1 "exceeds ceiling" "contract inside #[cfg(test)] mod ignored" --_internal-test "$td/cfgtest"; mk_case cfginner 0 '#![cfg(test)]\n#[contract("c")]\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "inner #![cfg(test)] ignores file contracts" --_internal-test "$td/cfginner"; mk_case testfn 0 '#[test]\nfn t() {\n  #[contract("c")]\n  fn inner() {}\n}\n'; assert_row 1 "exceeds ceiling" "contract inside #[test] fn ignored" --_internal-test "$td/testfn"; mk_case tokiotest 0 '#[tokio::test]\nasync fn t() {\n  #[contract("c")]\n  fn inner() {}\n}\n'; assert_row 1 "exceeds ceiling" "contract inside #[tokio::test] ignored" --_internal-test "$td/tokiotest"; mk_case cfgnn 0 '#[cfg(not(not(test)))]\nmod t {\n  #[contract("c")]\n  fn f() {}\n}\n'; assert_row 1 "exceeds ceiling" "contract inside #[cfg(not(not(test)))] ignored" --_internal-test "$td/cfgnn"; mk_case cfgany 0 '#[cfg(any())]\nmod dead {\n  #[contract("c")]\n  fn f() {}\n}\n'; assert_row 1 "exceeds ceiling" "contract inside #[cfg(any())] dead mod ignored" --_internal-test "$td/cfgany"; mk_case cfgstat 0 '#[cfg(test)]\nstatic A: [u8; 2] = {\n  #[contract("c")]\n  fn i() {}\n  [1, 2]\n};\n'; assert_row 1 "exceeds ceiling" "bracket depth in #[cfg(test)] static array does not reset cfg" --_internal-test "$td/cfgstat"; mk_case cfgnottest 0 '#[cfg(not(test))]\nmod p {\n  #[contract("c")]\n  fn f() {}\n}\n'; assert_row 0 "1/1 annotated" "contract inside #[cfg(not(test))] passes" --_internal-test "$td/cfgnottest"; mk_case cfgsp 0 'pub fn bad() {}\n# [cfg(test)]\nmod t {\n  #[contract("c")]\n  fn f() {}\n}\n'; assert_row 1 "exceeds ceiling" "spaced # [cfg(test)] ignored" --_internal-test "$td/cfgsp"; mk_case cfgml 0 'pub fn bad() {}\n#[cfg(\n  test\n)]\nmod t {\n  #[contract("c")]\n  fn f() {}\n}\n'; assert_row 1 "exceeds ceiling" "multiline #[cfg(test)] ignored" --_internal-test "$td/cfgml"; mk_case cfgall 0 'pub fn bad() {}\n#[cfg(all(test, unix))]\nmod t {\n  #[contract("c")]\n  fn f() {}\n}\n'; assert_row 1 "exceeds ceiling" "contract inside #[cfg(all(test, unix))] ignored" --_internal-test "$td/cfgall"; mk_case cfgarr 0 '#[cfg(test)]\nfn h(\n  v: [u8; 4],\n) -> bool {\n  #[contract("c")]\n  fn inner() {}\n}\n'; assert_row 1 "exceeds ceiling" "array semicolon in #[cfg(test)] sig does not reset cfg" --_internal-test "$td/cfgarr"; mk_case cfgsemi 0 '#[cfg(test)] mod t;\n#[contract("c")]\npub fn real() {}\n'; assert_row 0 "1/1 annotated" "contract after #[cfg(test)] mod t; passes" --_internal-test "$td/cfgsemi"; mk_case cfgafter 0 '#[cfg(test)]\nmod t { fn f() {} }\n#[contract("c")]\npub fn real() {}\n'; assert_row 0 "1/1 annotated" "contract after #[cfg(test)] mod block passes" --_internal-test "$td/cfgafter"
    mk_case incbad 0 '#[contract("c")]\ninclude!("gemm.inc");\n'; assert_row 1 "include!/escaping #[path] forbidden" "include! refused" --_internal-test "$td/incbad"; mk_case incbrace 0 '#[contract("c")]\ninclude!{"../other.rs"};\n'; assert_row 1 "include!/escaping #[path] forbidden" "include!{} refused" --_internal-test "$td/incbrace"; mk_case incbrack 0 '#[contract("c")]\ninclude!["../other.rs"];\n'; assert_row 1 "include!/escaping #[path] forbidden" "include![] refused" --_internal-test "$td/incbrack"; mk_case incml 0 '#[contract("c")]\ninclude\n!("gemm.inc");\n'; assert_row 1 "include!/escaping #[path] forbidden" "multiline include! refused" --_internal-test "$td/incml"; mk_case pathbad 0 '#[contract("c")]\n#[path = "../other.rs"] mod o;\n'; assert_row 1 "include!/escaping #[path] forbidden" "escaping #[path] refused" --_internal-test "$td/pathbad"; mk_case pathsp 0 '#[contract("c")]\n# [path = "../other.rs"] mod o;\n'; assert_row 1 "include!/escaping #[path] forbidden" "spaced # [path] refused" --_internal-test "$td/pathsp"; mk_case pathcfg 0 '#[contract("c")]\n#[cfg_attr(all(), path = "../other.rs")] mod o;\n'; assert_row 1 "include!/escaping #[path] forbidden" "cfg_attr path refused" --_internal-test "$td/pathcfg"; mk_case pathbr 0 '#[contract("c")]\n#[cfg_attr(feature = "]", path = "../other.rs")] mod o;\n'; assert_row 1 "include!/escaping #[path] forbidden" "cfg_attr with ] in string refused" --_internal-test "$td/pathbr"; mk_case pathml 0 '#[contract("c")]\n#[\npath = "../other.rs"]\nmod o;\n'; assert_row 1 "include!/escaping #[path] forbidden" "multiline escaping #[path] refused" --_internal-test "$td/pathml"; mk_case nonrs 0 '#[contract("c")]\npub fn k() {}\n'; printf 'pub fn x() {}\n' > "$td/nonrs/crates/aprender-gpu/src/kernels/extra.inc"; assert_row 1 "non-.rs file forbidden" "non-.rs .inc file refused" --_internal-test "$td/nonrs"
    mk_case bigf 0 '#[contract("c")]\npub fn k() {}\n'; awk 'BEGIN{for(i=0;i<2500;i++) print "// padding line to exceed 64KB pipe buffer 0123456789abcdef"}' >> "$td/bigf/crates/aprender-gpu/src/kernels/k.rs"; assert_row 0 "1/1 annotated" ">100KB file with early contract does not SIGPIPE" --_internal-test "$td/bigf"
    mk_case myattr 0 '#[my_contract("c")]\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "non-contract attr #[my_contract] ignored" --_internal-test "$td/myattr"; mk_case crline 0 '// cmt\r#[contract("c")]\npub fn k() {}\n'; assert_row 1 "exceeds ceiling" "bare CR inside line comment stays comment (rustc semantics)" --_internal-test "$td/crline"; mk_case crlfline 0 '// cmt\r\n#[contract("c")]\r\npub fn k() {}\r\n'; assert_row 0 "1/1 annotated" "CRLF line ending before contract passes" --_internal-test "$td/crlfline"
    mk_case nested 0 '#[contract("c")]\npub fn k() {}\n'; install -d "$td/nested/crates/aprender-gpu/src/kernels/gemm/basic"; printf 'pub fn s() {}\n' > "$td/nested/crates/aprender-gpu/src/kernels/gemm/basic/mod.rs"; assert_row 1 "exceeds ceiling" "subdir mod.rs kernel scanned" --_internal-test "$td/nested"
    mk_case excl 0 '#[contract("c")]\npub fn k() {}\n'; install -d "$td/excl/crates/aprender-gpu/src/kernels/tests"; printf 'pub fn extra() {}\n' > "$td/excl/crates/aprender-gpu/src/kernels/tests/t.rs"; assert_row 1 "exceeds ceiling" "tests/ subdir .rs scanned (no blind spot)" --_internal-test "$td/excl"
    install -d "$td/empty/crates/aprender-gpu/src/kernels" "$td/empty/scripts/ci"; printf '0\n' > "$td/empty/scripts/ci/ptx_contract_unannotated_max.txt"; assert_row 1 "anti-vacuity: 0 kernel files" "0 kernel files fails anti-vacuity" --_internal-test "$td/empty"
    install -d "$td/nodir/scripts/ci"; printf '0\n' > "$td/nodir/scripts/ci/ptx_contract_unannotated_max.txt"; assert_row 1 "missing or symlinked kernels dir" "missing kernels dir fails" --_internal-test "$td/nodir"
    install -d "$td/symdir/crates/aprender-gpu/src" "$td/symdir/scripts/ci"; printf '0\n' > "$td/symdir/scripts/ci/ptx_contract_unannotated_max.txt"; ln -s "$td/clean0/crates/aprender-gpu/src/kernels" "$td/symdir/crates/aprender-gpu/src/kernels"; assert_row 1 "symlinks forbidden" "symlinked kernels dir fails" --_internal-test "$td/symdir"
    install -d "$td/symsrc/crates/aprender-gpu" "$td/symsrc/scripts/ci"; printf '0\n' > "$td/symsrc/scripts/ci/ptx_contract_unannotated_max.txt"; ln -s "$td/clean0/crates/aprender-gpu/src" "$td/symsrc/crates/aprender-gpu/src"; assert_row 1 "symlinks forbidden" "symlinked ancestor src dir fails" --_internal-test "$td/symsrc"
    mk_case symf 0 '#[contract("c")]\n'; ln -s "$td/clean0/crates/aprender-gpu/src/kernels/k.rs" "$td/symf/crates/aprender-gpu/src/kernels/link.rs"; assert_row 1 "symlinks forbidden" "symlinked kernel file fails" --_internal-test "$td/symf"
    install -d "$td/nomax/crates/aprender-gpu/src/kernels"; printf '#[contract("c")]\n' > "$td/nomax/crates/aprender-gpu/src/kernels/k.rs"; assert_row 1 "missing or symlinked ceiling" "missing ceiling fails" --_internal-test "$td/nomax"
    mk_case symmax 0 '#[contract("c")]\n'; unlink "$td/symmax/scripts/ci/ptx_contract_unannotated_max.txt"; ln -s "$td/clean0/scripts/ci/ptx_contract_unannotated_max.txt" "$td/symmax/scripts/ci/ptx_contract_unannotated_max.txt"; assert_row 1 "symlinks forbidden" "symlinked ceiling fails" --_internal-test "$td/symmax"
    mk_case badmax0 '# comment only' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "comment-only ceiling fails" --_internal-test "$td/badmax0"; mk_case badmax2 $'0\n1' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "two-line ceiling fails" --_internal-test "$td/badmax2"; mk_case badmaxlz '01' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "leading-zero ceiling fails" --_internal-test "$td/badmaxlz"; mk_case badmaxna 'abc' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "non-numeric ceiling fails" --_internal-test "$td/badmaxna"; mk_case badmaxbig '1000000' '#[contract("c")]\n'; assert_row 1 "malformed ceiling" "oversized 7-digit ceiling fails" --_internal-test "$td/badmaxbig"
    assert_row 2 "usage:" "--self-test extra arg returns rc=2" --self-test extra; assert_row 2 "usage:" "--_internal-test missing arg returns rc=2" --_internal-test; assert_row 2 "usage:" "empty arg returns rc=2" ""; assert_row 2 "usage:" "unknown arg returns rc=2" --unknown
    assert_row 0 "PASS: ptx-contract-ratchet" "default no-arg dispatch passes on live repo"
    install -d "$td/defbad/scripts/ci" "$td/defbad/crates/aprender-gpu/src/kernels"; install -m 755 "$0" "$td/defbad/scripts/ci/ptx_contract_ratchet.sh"; printf '0\n' > "$td/defbad/scripts/ci/ptx_contract_unannotated_max.txt"; printf 'pub fn bad() {}\n' > "$td/defbad/crates/aprender-gpu/src/kernels/bad.rs"; n=$((n + 1)); local drc=0 dout=""; dout="$(bash "$td/defbad/scripts/ci/ptx_contract_ratchet.sh" 2>&1)" || drc=$?; [ "$drc" -eq 1 ] && [[ $dout == *"exceeds ceiling"* ]] && printf 'ok   row %s (rc=%s) default dispatch fails on violating tree\n' "$n" "$drc" || { printf 'FAIL row %s default-bad :: %s\n' "$n" "$dout" >&2; fails=1; }
    [ "$n" -eq 65 ] && [ "$fails" -eq 0 ] || { printf 'SELF-TEST FAILED (n=%s fails=%s)\n' "$n" "$fails" >&2; return 1; }
    printf 'SELF-TEST PASS (%s/%s)\n' "$n" "$n"
}

case "${1:-}" in
    --self-test) [ "$#" -eq 1 ] || { printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2; }; self_test ;;
    --_internal-test) [ "$#" -eq 2 ] || { printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2; }; check_root "$2" ;;
    "") [ "$#" -eq 0 ] || { printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2; }; check_root "$ROOT" ;;
    *) printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2 ;;
esac
