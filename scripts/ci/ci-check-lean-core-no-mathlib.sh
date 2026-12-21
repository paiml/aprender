#!/usr/bin/env bash
# Guard: ProvableContractsCore must remain Mathlib-free and escape-free
# so `lake build ProvableContractsCore` stays < 15s. Pure bash 3.2+ & POSIX awk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

check_lean_file() {
  local f="$1"
  [ -f "$f" ] && [ -r "$f" ] || { echo "FAIL: unreadable or dangling Lean file: $f" >&2; return 1; }
  tr '\r' '\n' < "$f" | awk -v fname="$f" '
    BEGIN { depth = 0; instr = 0; interp = 0; ibrace = 0; bad = 0; pending_imp = 0 }
    {
      s = $0; n = length(s); out = ""; i = 1
      while (i <= n) {
        c = substr(s, i, 1); c2 = (i < n) ? substr(s, i, 2) : ""
        if (depth > 0) {
          if (c2 == "/-") { depth++; i += 2; continue }
          if (c2 == "-/") { depth--; i += 2; out = out " "; continue }
          i++; continue
        }
        if (instr && ibrace == 0) {
          if (c == "\\" && i < n) { i += 2; continue }
          if (interp && c == "{") { ibrace = 1; out = out " "; i++; continue }
          if (c == "\"") { instr = 0; interp = 0; out = out " " }
          i++; continue
        }
        if (ibrace > 0) {
          if (c == "{") { ibrace++ } else if (c == "}") { ibrace--; if (ibrace == 0) { out = out " "; i++; continue } }
        }
        if (c2 == "--") { break }
        if (c2 == "/-") { depth++; i += 2; continue }
        if (c == "'"'"'") {
          if (substr(s, i + 1, 1) == "\\" && substr(s, i + 3, 1) == "'"'"'") { i += 4; out = out " "; continue }
          if (substr(s, i + 2, 1) == "'"'"'") { i += 3; out = out " "; continue }
        }
        if (c == "\"") { instr = 1; interp = (i > 1 && substr(s, i - 1, 1) == "!") ? 1 : 0; i++; continue }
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
      if (out ~ /(^|[^A-Za-z0-9_'\''])(sorry|sorryAx|admit|axiom|native_decide|unsafe|implemented_by|extern|ofReduceBool|trustCompiler)([^A-Za-z0-9_'\'']|$)/) {
        print "FAIL: forbidden escape/axiom in ProvableContractsCore: " fname ":" NR > "/dev/stderr"
        bad = 1
      }
    }
    END { if (bad) { exit 1 } }
  '
}

check_dir() {
  local lean_dir="$1" root_file sub_dir list_tmp f n=0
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
  local pass=0 expected=31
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
  case_row "interp-string-sorry-fail" 1 'def s : String := s!"{by sorry}"\n'
  case_row "char-lit-quote-sorry-fail" 1 'def q : Char := '\''"'\''; theorem t : False := by sorry\n'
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
  case_row "ident-word-boundary-ok" 0 'theorem sorry_free : True := trivial\n'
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
