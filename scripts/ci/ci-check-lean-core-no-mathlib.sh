#!/usr/bin/env bash
# Guard: ProvableContractsCore must remain Mathlib-free and escape-free
# so `lake build ProvableContractsCore` stays < 15s. Pure bash 3.2+ & POSIX awk.
# Fail-closed design: strips only `--` and nested `/- -/` comments (never skips string
# literals, and refuses `"` followed by `--` or `/-` on a line) so no string/raw-string/
# char-literal/interpolation construct can ever hide a forbidden import or escape hatch.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

check_lean_file() {
  local f="$1"
  [ -f "$f" ] && [ -r "$f" ] || { echo "FAIL: unreadable or dangling Lean file: $f" >&2; return 1; }
  tr '\r' '\n' < "$f" | LC_ALL=C.UTF-8 awk -v fname="$f" '
    BEGIN { depth = 0; bad = 0; pending_imp = 0; seen_q = 0 }
    {
      s = $0
      if (NR == 1) { sub(/^\xef\xbb\xbf/, "", s) }
      n = length(s); out = ""; i = 1
      while (i <= n) {
        c = substr(s, i, 1); c2 = (i < n) ? substr(s, i, 2) : ""
        if (depth > 0) {
          if (c2 == "/-") { depth++; i += 2; continue }
          if (c2 == "-/") { depth--; i += 2; out = out " "; continue }
          i++; continue
        }
        if (c == "\"") { seen_q = 1; out = out c; i++; continue }
        if (c2 == "--") {
          if (seen_q) { print "FAIL: ambiguous comment delimiter after quote: " fname ":" NR > "/dev/stderr"; bad = 1 }
          break
        }
        if (c2 == "/-") {
          if (seen_q) { print "FAIL: ambiguous block-comment after quote: " fname ":" NR > "/dev/stderr"; bad = 1 }
          depth++; i += 2; continue
        }
        out = out c; i++
      }
      gsub(/«|»/, "", out)
      if ((pending_imp && out ~ /^[[:space:]]*(all[[:space:]]+)?(Mathlib|ProvableContracts)([.[:space:]]|$)/) ||
          out ~ /(^|[[:space:]])import[[:space:]]+(all[[:space:]]+)?(Mathlib|ProvableContracts)([.[:space:]]|$)/) {
        print "FAIL: Mathlib/non-Core import forbidden in ProvableContractsCore: " fname ":" NR > "/dev/stderr"
        bad = 1
      }
      if (out ~ /[^[:space:]]/) {
        pending_imp = (out ~ /(^|[[:space:]])import([[:space:]]+all)?[[:space:]]*$/) ? 1 : 0
      }
      if (out ~ /(^|[^[:alnum:]_])(sorry|sorryAx|admit|axiom|native_decide|unsafe|implemented_by|extern|ofReduceBool|trustCompiler)([^[:alnum:]_'\''₀₁₂₃₄₅₆₇₈₉]|$)/) {
        print "FAIL: forbidden escape/axiom in ProvableContractsCore: " fname ":" NR > "/dev/stderr"
        bad = 1
      }
    }
    END { if (bad) { exit 1 } }
  '
}

check_dir() {
  local lean_dir="$1" root_file sub_dir list_tmp f n=0
  printf '⟨sorry⟩\n' | LC_ALL=C.UTF-8 awk 'BEGIN{ok=0} /(^|[^[:alnum:]_])sorry([^[:alnum:]_'\''₀₁₂₃₄₅₆₇₈₉]|$)/{ok=1} END{exit(ok?0:1)}' 2>/dev/null \
    || { echo "FAIL: C.UTF-8 locale unavailable for Unicode-aware awk guard" >&2; return 1; }
  root_file="$lean_dir/ProvableContractsCore.lean"
  sub_dir="$lean_dir/ProvableContractsCore"
  [ -f "$root_file" ] && [ -r "$root_file" ] || { echo "FAIL: missing/unreadable $root_file" >&2; return 1; }
  [ -d "$sub_dir" ] || { echo "FAIL: missing directory $sub_dir" >&2; return 1; }
  check_lean_file "$root_file" || return 1
  list_tmp="$(mktemp "${TMPDIR:-/tmp}/lean-core-list-XXXXXX")"
  find "$sub_dir" -name '*.lean' | LC_ALL=C sort > "$list_tmp"
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    n=$((n + 1))
    check_lean_file "$f" || { rm -f "$list_tmp"; return 1; }
  done < "$list_tmp"
  rm -f "$list_tmp"
  [ "$n" -gt 0 ] || { echo "FAIL: anti-vacuity: 0 .lean files under $sub_dir" >&2; return 1; }
  echo "PASS: ProvableContractsCore clean ($((n + 1)) Lean files, 0 Mathlib/escapes)"
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/lean-core-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0 expected=45
  run_row() {
    local nm="$1" want="$2" d="$3" rc=0
    bash "$0" --_internal-test "$d" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want" >&2; return 1; }
    pass=$((pass + 1))
  }
  case_row() {
    local nm="$1" want="$2" body="$3" d="$td/$1"
    mkdir -p "$d/ProvableContractsCore"
    printf -- 'import ProvableContractsCore.A\n' > "$d/ProvableContractsCore.lean"
    printf -- '%b' "$body" > "$d/ProvableContractsCore/A.lean"
    run_row "$nm" "$want" "$d"
  }
  case_row "clean-core" 0 'theorem t (n : Nat) : n = n := rfl\n'
  mkdir -p "$td/empty/ProvableContractsCore"; printf -- '-- empty\n' > "$td/empty/ProvableContractsCore.lean"
  run_row "anti-vacuity-empty" 1 "$td/empty"
  mkdir -p "$td/noroot/ProvableContractsCore"; printf -- 'theorem t : True := trivial\n' > "$td/noroot/ProvableContractsCore/A.lean"
  run_row "missing-root" 1 "$td/noroot"
  mkdir -p "$td/rootimp/ProvableContractsCore"; printf -- 'import Mathlib\n' > "$td/rootimp/ProvableContractsCore.lean"
  printf -- 'theorem t : True := trivial\n' > "$td/rootimp/ProvableContractsCore/A.lean"
  run_row "root-import-mathlib" 1 "$td/rootimp"
  case_row "import-mathlib" 1 'import Mathlib\n'
  case_row "bom-import-mathlib" 1 '\xef\xbb\xbfimport Mathlib\n'
  case_row "import-mathlib-sub" 1 'import Mathlib.Data.Real.Basic\n'
  case_row "import-noncore-lib" 1 'import ProvableContracts.Basic\n'
  case_row "public-import-mathlib" 1 '  public import Mathlib.Tactic\n'
  case_row "import-all-mathlib" 1 'import all Mathlib.Data.Nat.Basic\n'
  case_row "multiline-import-mathlib" 1 'import\n  Mathlib.Data.Nat.Basic\n'
  case_row "guillemet-mathlib" 1 'import «Mathlib».Data.Nat.Basic\n'
  case_row "line-comment-ok" 0 '-- import Mathlib\ntheorem t : True := trivial\n'
  case_row "block-comment-ok" 0 '/- import Mathlib -/\ntheorem t : True := trivial\n'
  case_row "nested-block-comment-ok" 0 '/- outer /- inner -/ import Mathlib -/\ntheorem t : True := trivial\n'
  case_row "after-block-comment-fail" 1 '/- ok -/ import Mathlib\n'
  case_row "cr-only-mathlib-fail" 1 'import Init\rimport Mathlib.Data.Nat.Basic\r'
  case_row "multiline-string-sorry-fail" 1 'def s := "line1\nline2"; theorem t : False := by sorry\n'
  case_row "multiline-string-dashdash-fail" 1 'def s := "a\n-- x"; axiom bad : False\n'
  case_row "multiline-string-blockc-fail" 1 'def s := "a\n/- x -/"; axiom bad : False\n'
  case_row "interp-comment-sorry-fail" 1 'def s := s!"{ "--" }"; theorem t : False := by sorry\n'
  case_row "interp-block-sorry-fail" 1 'def s := s!"{ "/-" }"; theorem t : False := by sorry\n'
  case_row "raw-string-slash-sorry-fail" 1 'def s := r"C:\\"\ntheorem t : False := by sorry\n'
  case_row "raw-hash-string-sorry-fail" 1 'def s := r#"a"b"#\ntheorem t : False := by sorry\n'
  case_row "char-lit-quote-sorry-fail" 1 'def q : Char := '\''"'\''; theorem t : False := by sorry\n'
  case_row "char-lit-a-sorry-fail" 1 'def q := '\''a'\''sorry\n'
  case_row "unicode-angle-sorry-fail" 1 'theorem t : True ∧ False := ⟨trivial, sorry⟩\n'
  case_row "unicode-arrow-sorry-fail" 1 'def f := fun (_ : Nat) →sorry\n'
  case_row "unicode-angle-native-decide-fail" 1 'theorem t : 1 = 1 := ⟨native_decide⟩\n'
  case_row "ofReduceBool-fail" 1 'theorem t : False := Lean.ofReduceBool\n'
  case_row "trustCompiler-fail" 1 'theorem t : False := Lean.trustCompiler\n'
  case_row "guillemet-sorry-fail" 1 'theorem t : False := by «sorry»\n'
  case_row "sorry-fail" 1 'theorem t : False := by sorry\n'
  case_row "sorryAx-fail" 1 'theorem t : False := sorryAx False false\n'
  case_row "admit-fail" 1 'theorem t : False := by admit\n'
  case_row "axiom-fail" 1 'axiom bad : False\n'
  case_row "axiom-multiline-fail" 1 'axiom\n  bad : False\n'
  case_row "native-decide-fail" 1 'theorem t : 1 = 1 := by native_decide\n'
  case_row "unsafe-fail" 1 'unsafe def u : Nat := 0\n'
  case_row "implemented-by-fail" 1 '@[implemented_by f] def g : Nat := 0\n'
  case_row "extern-fail" 1 '@[extern "c_fn"] opaque h : Nat\n'
  case_row "ident-ascii-boundary-ok" 0 'theorem sorry_free : True := trivial\n'
  case_row "ident-unicode-subscript-ok" 0 'theorem sorry₁ : True := trivial\n'
  case_row "ident-unicode-greek-ok" 0 'theorem sorryα : True := trivial\ntheorem αsorry : True := trivial\n'
  mkdir -p "$td/sym/ProvableContractsCore"; printf -- 'import ProvableContractsCore.A\n' > "$td/sym/ProvableContractsCore.lean"
  ln -s "$td/nonexistent.lean" "$td/sym/ProvableContractsCore/A.lean"
  run_row "dangling-symlink-fail" 1 "$td/sym"
  [ "$pass" -eq "$expected" ] || { echo "SELF-TEST COUNT MISMATCH: $pass != $expected" >&2; return 1; }
  echo "SELF-TEST PASS ($pass/$expected)"
}

case "${1:-}" in
  --self-test) self_test ;;
  --_internal-test) [ $# -eq 2 ] || exit 2; check_dir "$2" ;;
  "") check_dir "$ROOT/crates/aprender-contracts-staging/lean" ;;
  *) echo "usage: $0 [--self-test]" >&2; exit 2 ;;
esac
