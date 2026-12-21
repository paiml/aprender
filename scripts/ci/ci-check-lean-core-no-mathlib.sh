#!/usr/bin/env bash
# Guard: ProvableContractsCore must remain Mathlib-free, sorry-free, and custom-axiom-free
# so `lake build ProvableContractsCore` stays < 15s cold/warm. Pure bash 3.2+ & POSIX awk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

check_lean_file() {
  local f="$1"
  [ -f "$f" ] && [ -r "$f" ] || { echo "FAIL: unreadable or dangling Lean file: $f" >&2; return 1; }
  tr '\r' '\n' < "$f" | awk -v fname="$f" '
    BEGIN { depth = 0; bad = 0; pending_imp = 0 }
    {
      s = $0; n = length(s); out = ""; i = 1; instr = 0
      while (i <= n) {
        c = substr(s, i, 1); c2 = (i < n) ? substr(s, i, 2) : ""
        if (depth > 0) {
          if (c2 == "/-") { depth++; i += 2; continue }
          if (c2 == "-/") { depth--; i += 2; out = out " "; continue }
          i++; continue
        }
        if (instr) {
          if (c == "\\" && i < n) { i += 2; continue }
          if (c == "\"") { instr = 0; out = out " " }
          i++; continue
        }
        if (c2 == "--") { break }
        if (c2 == "/-") { depth++; i += 2; continue }
        if (c == "\"") { instr = 1; i++; continue }
        out = out c; i++
      }
      if (pending_imp && out ~ /^[[:space:]]*(all[[:space:]]+)?Mathlib([.[:space:]]|$)/) {
        print "FAIL: Mathlib import forbidden in ProvableContractsCore: " fname ":" NR > "/dev/stderr"
        bad = 1
      }
      if (out ~ /[^[:space:]]/) {
        pending_imp = (out ~ /(^|[[:space:]])import([[:space:]]+all)?[[:space:]]*$/) ? 1 : 0
      }
      if (out ~ /(^|[[:space:]])import[[:space:]]+(all[[:space:]]+)?Mathlib([.[:space:]]|$)/) {
        print "FAIL: Mathlib import forbidden in ProvableContractsCore: " fname ":" NR > "/dev/stderr"
        bad = 1
      }
      if (out ~ /(^|[^A-Za-z0-9_'\''])(sorry|admit)([^A-Za-z0-9_'\'']|$)/) {
        print "FAIL: sorry/admit forbidden in ProvableContractsCore: " fname ":" NR > "/dev/stderr"
        bad = 1
      }
      if (out ~ /(^|[^A-Za-z0-9_'\''])axiom[[:space:]]+/) {
        print "FAIL: custom axiom forbidden in ProvableContractsCore: " fname ":" NR > "/dev/stderr"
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
  echo "PASS: ProvableContractsCore clean ($((n + 1)) Lean files, 0 Mathlib/sorry/axiom)"
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/lean-core-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0 expected=19
  make_case() {
    local d="$1" body="$2"
    mkdir -p "$d/ProvableContractsCore"
    printf -- 'import ProvableContractsCore.A\n' > "$d/ProvableContractsCore.lean"
    printf -- '%b' "$body" > "$d/ProvableContractsCore/A.lean"
  }
  run_row() {
    local nm="$1" want="$2" d="$3" rc=0
    bash "$0" --_internal-test "$d" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want" >&2; return 1; }
    pass=$((pass + 1))
  }
  make_case "$td/ok" 'theorem t (n : Nat) : n = n := rfl\n'
  run_row "clean-core" 0 "$td/ok"
  mkdir -p "$td/empty/ProvableContractsCore"
  printf -- '-- empty\n' > "$td/empty/ProvableContractsCore.lean"
  run_row "anti-vacuity-empty" 1 "$td/empty"
  mkdir -p "$td/noroot/ProvableContractsCore"
  printf -- 'theorem t : True := trivial\n' > "$td/noroot/ProvableContractsCore/A.lean"
  run_row "missing-root" 1 "$td/noroot"
  mkdir -p "$td/rootimp/ProvableContractsCore"
  printf -- 'import Mathlib\n' > "$td/rootimp/ProvableContractsCore.lean"
  printf -- 'theorem t : True := trivial\n' > "$td/rootimp/ProvableContractsCore/A.lean"
  run_row "root-import-mathlib" 1 "$td/rootimp"
  make_case "$td/imp1" 'import Mathlib\n'
  run_row "import-mathlib" 1 "$td/imp1"
  make_case "$td/imp2" 'import Mathlib.Data.Real.Basic\n'
  run_row "import-mathlib-sub" 1 "$td/imp2"
  make_case "$td/imp3" '  public import Mathlib.Tactic\n'
  run_row "public-import-mathlib" 1 "$td/imp3"
  make_case "$td/imp4" 'import all Mathlib.Data.Nat.Basic\n'
  run_row "import-all-mathlib" 1 "$td/imp4"
  make_case "$td/imp5" 'import\n  Mathlib.Data.Nat.Basic\n'
  run_row "multiline-import-mathlib" 1 "$td/imp5"
  make_case "$td/cmt1" '-- import Mathlib\ntheorem t : True := trivial\n'
  run_row "line-comment-ok" 0 "$td/cmt1"
  make_case "$td/cmt2" '/- import Mathlib -/\ntheorem t : True := trivial\n'
  run_row "block-comment-ok" 0 "$td/cmt2"
  make_case "$td/cmt3" '/- outer /- inner -/ import Mathlib -/\ntheorem t : True := trivial\n'
  run_row "nested-block-comment-ok" 0 "$td/cmt3"
  make_case "$td/cmt4" '/- ok -/ import Mathlib\n'
  run_row "after-block-comment-fail" 1 "$td/cmt4"
  make_case "$td/cr" 'import Init\rimport Mathlib.Data.Nat.Basic\r'
  run_row "cr-only-mathlib-fail" 1 "$td/cr"
  make_case "$td/sorry" 'theorem t : False := by sorry\n'
  run_row "sorry-fail" 1 "$td/sorry"
  make_case "$td/admit" 'theorem t : False := by admit\n'
  run_row "admit-fail" 1 "$td/admit"
  make_case "$td/axiom" 'axiom bad : False\n'
  run_row "axiom-fail" 1 "$td/axiom"
  make_case "$td/ident" 'theorem sorry_free : True := trivial\n'
  run_row "ident-word-boundary-ok" 0 "$td/ident"
  mkdir -p "$td/sym/ProvableContractsCore"
  printf -- 'import ProvableContractsCore.A\n' > "$td/sym/ProvableContractsCore.lean"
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
