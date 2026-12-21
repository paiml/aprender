#!/usr/bin/env bash
# Guard: ProvableContractsCore (built via `lake build ProvableContractsCore`) must remain Mathlib-free
# (Init/Std/ProvableContractsCore imports only), attribute-free (@[ banned), and escape/metaprogramming-free
# so `lake build ProvableContractsCore` stays < 15s. Also allowlists lakefile.lean (requiring ProvableContractsCore srcDir := ".").
# Out of scope (disclosed): static guard for ProvableContractsCore only; does not scan ProvableContracts/, test/, lake-manifest.json, or run Lake/Lean elaboration.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

check_lean_file() {
  local f="$1" mode="${2:-core}"
  [ -f "$f" ] && [ -r "$f" ] || { echo "FAIL: unreadable or dangling Lean file: $f" >&2; return 1; }
  tr '\r' '\n' < "$f" | LC_ALL=C.UTF-8 awk -v fname="$f" -v mode="$mode" '
    BEGIN { depth = 0; bad = 0; pending_imp = 0; in_imp = 0; seen_q = 0; sec = ""; seen_core = 0; core_src = 0 }
    {
      s = $0; gsub(/\xef\xbb\xbf/, "", s); n = length(s); out = ""; i = 1
      while (i <= n) {
        c = substr(s, i, 1); c2 = (i < n) ? substr(s, i, 2) : ""
        if (depth > 0) { if (c2 == "/-") { depth++; i += 2; continue }; if (c2 == "-/") { depth--; i += 2; out = out " "; continue }; i++; continue }
        if (c == "\"") { seen_q = 1; out = out c; i++; continue }
        if (c2 == "--") { if (seen_q) { print "FAIL: ambiguous -- after quote: " fname ":" NR > "/dev/stderr"; bad = 1 }; break }
        if (c2 == "/-") { if (seen_q) { print "FAIL: ambiguous /- after quote: " fname ":" NR > "/dev/stderr"; bad = 1 }; depth++; i += 2; continue }
        if (c == "«" || c == "»") { print "FAIL: guillemet forbidden: " fname ":" NR > "/dev/stderr"; bad = 1; break }
        out = out c; i++
      }
      gsub(/λ|Σ|Π/, " ", out)
      if (mode == "core") {
        imp_s = ""; cont_mod = (in_imp && out ~ /^[[:space:]]*[A-Za-z][A-Za-z0-9_.]*([[:space:]]+[A-Za-z][A-Za-z0-9_.]*)*[[:space:]]*$/ && out !~ /^[[:space:]]*(namespace|end|section|open|def|theorem|lemma|structure|inductive|class|instance|abbrev|opaque|example|variable|universe|set_option|deriving|noncomputable|protected|partial|mutual|where|(private|public)[[:space:]]+(def|theorem|lemma|structure|inductive|class|instance|abbrev|opaque|noncomputable))([[:space:]]|$)/) ? 1 : 0
        if ((pending_imp && out ~ /[^[:space:]]/) || cont_mod) { imp_s = out }
        else if (match(out, /(^|[[:space:]])import([[:space:]]|$)/)) { imp_s = substr(out, RSTART + RLENGTH) }
        if (imp_s != "") {
          nt = split(imp_s, ts, /[[:space:]]+/)
          for (ti = 1; ti <= nt; ti++) {
            if (ts[ti] == "" || ts[ti] ~ /^(all|public|private|import)$/) { continue }
            if (ts[ti] !~ /^(Init|Std|ProvableContractsCore)(\.|$)/) { print "FAIL: non-allowlisted import " ts[ti] ": " fname ":" NR > "/dev/stderr"; bad = 1 }
          }
        }
        if (out ~ /[^[:space:]]/) { pending_imp = (out ~ /(^|[[:space:]])import([[:space:]]+(all|public|private))?[[:space:]]*$/ || (pending_imp && out ~ /^[[:space:]]*(all|public|private)[[:space:]]*$/)) ? 1 : 0; in_imp = (out ~ /(^|[[:space:]])import([[:space:]]|$)/ || pending_imp || cont_mod) ? 1 : 0 }
        if (out ~ /@([[:space:]]*\[|[[:space:]]*$)/ || out ~ /(^|[^[:alpha:]_])attribute([^[:alnum:]_'\''₀₁₂₃₄₅₆₇₈₉]|$)/) { print "FAIL: attribute forbidden in ProvableContractsCore: " fname ":" NR > "/dev/stderr"; bad = 1 }
      } else if (mode == "lakefile") {
        if (out ~ /^[[:space:]]*$/ || out ~ /^(import Lake|open Lake DSL|@\[default_target(, test_driver)?\])[[:space:]]*$/) { next }
        if (out ~ /^package [A-Za-z_][A-Za-z0-9_]* where[[:space:]]*$/) { sec = "pkg"; next }
        if (out ~ /^lean_lib ProvableContractsCore where[[:space:]]*$/) { sec = "core"; seen_core = 1; next }
        if (out ~ /^lean_lib ProvableContracts where[[:space:]]*$/) { sec = "lib"; next }
        if (out ~ /^lean_exe test where[[:space:]]*$/) { sec = "exe"; next }
        if (out ~ /^require mathlib from git[[:space:]]*$/) { sec = "req"; next }
        if ((sec == "core" || sec == "lib") && out ~ /^[[:space:]]+srcDir := "\."[[:space:]]*$/) { if (sec == "core") { core_src = 1 }; next }
        if (sec == "exe" && out ~ /^[[:space:]]+(root := `Test|srcDir := "test")[[:space:]]*$/) { next }
        if ((sec == "pkg" && out ~ /^[[:space:]]+(leanOptions := #\[|⟨`[A-Za-z_][A-Za-z0-9_]*, (true|false)⟩|\])$/) || (sec == "req" && out ~ /^[[:space:]]+"https:\/\/github\.com\/leanprover-community\/mathlib4" @ "[0-9a-f]{40}"[[:space:]]*$/)) { next }
        print "FAIL: non-allowlisted lakefile line: " fname ":" NR > "/dev/stderr"; bad = 1
      }
      if (out ~ /(^|[^[:alpha:]_])(sorry|sorryAx|admit|axiom|native_decide|bv_decide|native|[A-Za-z0-9_]*[Uu]nsafe[A-Za-z0-9_]*|implemented_by|extern|ofReduceBool|ofReduceNat|reduceBool|reduceNat|trustCompiler|skipKernelTC|mkSorry|run_cmd|run_elab|run_tac|run_meta|initialize|builtin_initialize|elab|elab_rules|macro|macro_rules)([^[:alnum:]_'\''₀₁₂₃₄₅₆₇₈₉]|$)/ ||
          out ~ /#eval([^[:alnum:]_]|$)/) {
        print "FAIL: forbidden escape/metaprogramming: " fname ":" NR > "/dev/stderr"; bad = 1
      }
    }
    END { if (mode == "lakefile" && (!seen_core || !core_src)) { print "FAIL: lakefile missing ProvableContractsCore srcDir: " fname > "/dev/stderr"; bad = 1 }; if (depth > 0) { print "FAIL: unterminated block comment in " fname > "/dev/stderr"; bad = 1 }; if (bad) { exit 1 } }
  '
}

check_dir() {
  local lean_dir="$1" root_file sub_dir lake_file list_tmp syms f n=0
  printf '⟨sorry⟩\n' | LC_ALL=C.UTF-8 awk 'BEGIN{ok=0} /(^|[^[:alnum:]_])sorry([^[:alnum:]_'\''₀₁₂₃₄₅₆₇₈₉]|$)/{ok=1} END{exit(ok?0:1)}' 2>/dev/null \
    || { echo "FAIL: C.UTF-8 locale unavailable for Unicode-aware awk guard" >&2; return 1; }
  root_file="$lean_dir/ProvableContractsCore.lean"; sub_dir="$lean_dir/ProvableContractsCore"; lake_file="$lean_dir/lakefile.lean"
  [ -f "$root_file" ] && [ -r "$root_file" ] && [ ! -L "$root_file" ] || { echo "FAIL: missing/unreadable/symlink $root_file" >&2; return 1; }
  [ -d "$sub_dir" ] && [ ! -L "$sub_dir" ] || { echo "FAIL: missing/symlink directory $sub_dir" >&2; return 1; }
  syms="$(find "$sub_dir" -type l)"
  [ -z "$syms" ] || { echo "FAIL: symlinks forbidden under $sub_dir: $syms" >&2; return 1; }
  for p in "$lean_dir/Init" "$lean_dir/Init.lean" "$lean_dir/Std" "$lean_dir/Std.lean" "$lean_dir/lakefile.toml"; do
    [ ! -e "$p" ] && [ ! -L "$p" ] || { echo "FAIL: forbidden shadow/toml file: $p" >&2; return 1; }
  done
  [ -f "$lake_file" ] && [ -r "$lake_file" ] && [ ! -L "$lake_file" ] || { echo "FAIL: missing/unreadable/symlink $lake_file" >&2; return 1; }
  check_lean_file "$lake_file" "lakefile" || return 1
  check_lean_file "$root_file" "core" || return 1
  list_tmp="$(mktemp "${TMPDIR:-/tmp}/lean-core-list-XXXXXX")"
  trap 'rm -f "${list_tmp:-}"' RETURN
  find "$sub_dir" -name '*.lean' | LC_ALL=C sort > "$list_tmp"
  while IFS= read -r f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    check_lean_file "$f" "core" || return 1
  done < "$list_tmp"
  [ "$n" -gt 0 ] || { echo "FAIL: anti-vacuity: 0 .lean files under $sub_dir" >&2; return 1; }
  echo "PASS: ProvableContractsCore clean ($((n + 1)) Lean files, 0 Mathlib/escapes)"
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/lean-core-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0 expected=155 lf_ok='import Lake\nlean_lib ProvableContractsCore where\n  srcDir := "."\n'
  local M_OK="PASS: ProvableContractsCore clean" M_IMP="FAIL: non-allowlisted import" M_ESC="FAIL: forbidden escape/metaprogramming" M_ATTR="FAIL: attribute forbidden" M_LF="FAIL: non-allowlisted lakefile line" M_GUIL="FAIL: guillemet forbidden"
  run_row() { local nm="$1" want="$2" msg="$3" d="$4" rc=0 out=""; out="$(bash "$0" --_internal-test "$d" 2>&1)" || rc=$?; [ "$rc" -eq "$want" ] && printf '%s\n' "$out" | grep -qF -- "$msg" || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want msg=$msg out=$out" >&2; return 1; }; pass=$((pass + 1)); }
  case_row() { local nm="$1" want="$2" msg="$3" body="$4" d="$td/$1"; mkdir -p "$d/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$d/lakefile.lean"; printf -- 'import ProvableContractsCore.A\n' > "$d/ProvableContractsCore.lean"; printf -- '%b' "$body" > "$d/ProvableContractsCore/A.lean"; run_row "$nm" "$want" "$msg" "$d"; }
  lake_row() { local nm="$1" want="$2" msg="$3" lf="$4" d="$td/$1"; mkdir -p "$d/ProvableContractsCore"; printf -- 'import ProvableContractsCore.A\n' > "$d/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$d/ProvableContractsCore/A.lean"; printf -- '%b' "$lf" > "$d/lakefile.lean"; run_row "$nm" "$want" "$msg" "$d"; }
  case_row "clean-core" 0 "$M_OK" 'theorem t (n : Nat) : n = n := rfl\n'
  mkdir -p "$td/empty/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$td/empty/lakefile.lean"; printf -- '-- empty\n' > "$td/empty/ProvableContractsCore.lean"; run_row "anti-vacuity-empty" 1 "FAIL: anti-vacuity" "$td/empty"
  mkdir -p "$td/noroot/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$td/noroot/lakefile.lean"; printf -- 'theorem t : True := trivial\n' > "$td/noroot/ProvableContractsCore/A.lean"; run_row "missing-root" 1 "FAIL: missing/unreadable/symlink" "$td/noroot"
  mkdir -p "$td/symroot/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$td/symroot/lakefile.lean"; printf -- 'theorem t : True := trivial\n' > "$td/symroot/ProvableContractsCore/A.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/symroot/real.lean"; ln -s "$td/symroot/real.lean" "$td/symroot/ProvableContractsCore.lean"; run_row "symlink-root-fail" 1 "FAIL: missing/unreadable/symlink" "$td/symroot"
  mkdir -p "$td/rootimp/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$td/rootimp/lakefile.lean"; printf -- 'import Mathlib\n' > "$td/rootimp/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/rootimp/ProvableContractsCore/A.lean"; run_row "root-import-mathlib" 1 "$M_IMP" "$td/rootimp"
  case_row "import-mathlib" 1 "$M_IMP" 'import Mathlib\n'; case_row "import-tab-mathlib-fail" 1 "$M_IMP Mathlib" 'import\tMathlib\n'; case_row "import-tab-init-ok" 0 "$M_OK" 'import\tInit\n'; case_row "bom-import-mathlib" 1 "$M_IMP" '\xef\xbb\xbfimport Mathlib\n'; case_row "double-bom-mathlib-fail" 1 "$M_IMP" '\xef\xbb\xbf\xef\xbb\xbfimport Mathlib\n'; case_row "cr-bom-mathlib-fail" 1 "$M_IMP" '\r\xef\xbb\xbfimport Mathlib\n'; case_row "import-initfoo-fail" 1 "$M_IMP Initfoo" 'import Initfoo\n'; case_row "import-stdfoo-fail" 1 "$M_IMP Stdfoo" 'import Stdfoo\n'
  case_row "import-mathlib-sub" 1 "$M_IMP" 'import Mathlib.Data.Real.Basic\n'; case_row "import-noncore-lib" 1 "$M_IMP" 'import ProvableContracts.Basic\n'
  case_row "import-batteries-fail" 1 "$M_IMP" 'import Batteries.Data.List.Basic\n'; case_row "import-aesop-fail" 1 "$M_IMP" 'import Aesop\n'
  case_row "import-multi-same-line-fail" 1 "$M_IMP" 'import Mathlib import Init\n'; case_row "import-multi-second-mathlib-fail" 1 "$M_IMP Mathlib" 'import Init import Mathlib\n'; case_row "import-two-mods-mathlib-fail" 1 "$M_IMP Mathlib" 'import Init Mathlib.Data.Nat.Basic\n'; case_row "import-multi-cmt-fail" 1 "$M_IMP" 'import Mathlib /- x -/ import Init\n'
  case_row "public-import-mathlib" 1 "$M_IMP" '  public import Mathlib.Tactic\n'; case_row "import-all-mathlib" 1 "$M_IMP" 'import all Mathlib.Data.Nat.Basic\n'; case_row "import-all-init-ok" 0 "$M_OK" 'import all Init.Prelude\n'; case_row "import-public-init-ok" 0 "$M_OK" 'import public Init.Prelude\n'; case_row "multiline-import-all-init-ok" 0 "$M_OK" 'import all\n  Init.Prelude\n'
  case_row "multiline-import-mathlib" 1 "$M_IMP" 'import\n  Mathlib.Data.Nat.Basic\n'; case_row "multiline-import-trailsp-fail" 1 "$M_IMP Mathlib" 'import  \nMathlib.Data.Nat.Basic\n'; case_row "multiline-import-two-mods-fail" 1 "$M_IMP Mathlib" 'import\n  Init Mathlib.Data.Nat.Basic\n'; case_row "import-cont-after-mod-fail" 1 "$M_IMP Mathlib" 'import Init\n  Mathlib.Data.Nat.Basic\n'; case_row "import-cont-col0-fail" 1 "$M_IMP Mathlib" 'import Init\nMathlib.Data.Nat.Basic\n'; case_row "import-cont-all-fail" 1 "$M_IMP Mathlib" 'import Init\n  all Mathlib.Data.Nat.Basic\n'; case_row "import-cont-init-all-fail" 1 "$M_IMP Mathlib" 'import Init\n  Init all Mathlib.Data.Nat.Basic\n'; case_row "import-cont-lower-fail" 1 "$M_IMP mathlib" 'import Init\n  mathlib\n'; case_row "import-then-namespace-ok" 0 "$M_OK" 'import Init\nnamespace ProvableContractsCore\nend ProvableContractsCore\n'; case_row "import-cont-two-mods-fail" 1 "$M_IMP Mathlib" 'import Init\n  Init Mathlib.Data.Nat.Basic\n'; case_row "import-cont-after-mod-blank-fail" 1 "$M_IMP Mathlib" 'import Init\n\n  Mathlib.Data.Nat.Basic\n'; case_row "multiline-import-all-mathlib" 1 "$M_IMP Mathlib" 'import all\n  Mathlib.Data.Nat.Basic\n'; case_row "multiline-import-bare-all-fail" 1 "$M_IMP Mathlib" 'import\n  all\n  Mathlib.Data.Nat.Basic\n'; case_row "multiline-import-bare-pub-fail" 1 "$M_IMP Mathlib" 'import\n  public\n  Mathlib.Data.Nat.Basic\n'; case_row "multiline-import-bare-all-blank-fail" 1 "$M_IMP Mathlib" 'import\n  all\n\n  Mathlib.Data.Nat.Basic\n'; case_row "multiline-import-blank-mathlib" 1 "$M_IMP" 'import\n\nMathlib.Data.Nat.Basic\n'; case_row "multiline-import-boundary-fail" 1 "$M_IMP ProvableContractsCoreX" 'import\n  ProvableContractsCoreX\n'; case_row "import-std-single-ok" 0 "$M_OK" 'import Std.Data.HashMap\n'; case_row "import-std-multiline-ok" 0 "$M_OK" 'import\n  Std.Data.HashMap\n'; case_row "import-init-multiline-ok" 0 "$M_OK" 'import\n  Init Std\n'; case_row "guillemet-mathlib" 1 "$M_GUIL" 'import «Mathlib».Data.Nat.Basic\n'
  case_row "line-comment-ok" 0 "$M_OK" '-- import Mathlib\ntheorem t : True := trivial\n'; case_row "block-comment-ok" 0 "$M_OK" '/- import Mathlib -/\ntheorem t : True := trivial\n'
  case_row "nested-block-comment-ok" 0 "$M_OK" '/- outer /- inner -/ import Mathlib -/\ntheorem t : True := trivial\n'; case_row "after-block-comment-fail" 1 "$M_IMP" '/- ok -/ import Mathlib\n'; case_row "block-comment-nospace-import-fail" 1 "$M_IMP Mathlib" '/- x -/import Mathlib\n'; case_row "import-blockc-nospace-fail" 1 "$M_IMP Mathlib" 'import/- c -/Mathlib.Data.Nat.Basic\n'
  case_row "cr-only-mathlib-fail" 1 "$M_IMP" '-- ok\rimport Mathlib.Data.Nat.Basic\r'; case_row "multiline-string-sorry-fail" 1 "$M_ESC" 'def s := "line1\nline2"; theorem t : False := by sorry\n'
  case_row "multiline-string-dashdash-fail" 1 "FAIL: ambiguous -- after quote" 'def s := "a\n-- x"; axiom bad : False\n'; case_row "multiline-string-blockc-fail" 1 "FAIL: ambiguous /- after quote" 'def s := "a\n/- x -/"; axiom bad : False\n'; case_row "sole-ambig-blockc-fail" 1 "FAIL: ambiguous /- after quote" 'def s := "a"\n/- ok -/\n'
  case_row "interp-comment-sorry-fail" 1 "FAIL: ambiguous -- after quote" 'def s := s!"{ "--" }"; theorem t : False := by sorry\n'; case_row "interp-block-sorry-fail" 1 "FAIL: ambiguous /- after quote" 'def s := s!"{ "/-" }"; theorem t : False := by sorry\n'
  case_row "raw-string-slash-sorry-fail" 1 "$M_ESC" 'def s := r"C:\\"\ntheorem t : False := by sorry\n'; case_row "raw-hash-string-sorry-fail" 1 "$M_ESC" 'def s := r#"a"b"#\ntheorem t : False := by sorry\n'
  case_row "char-lit-quote-sorry-fail" 1 "$M_ESC" 'def q : Char := '\''"'\''; theorem t : False := by sorry\n'; case_row "char-lit-a-sorry-fail" 1 "$M_ESC" 'def q := '\''a'\''sorry\n'
  case_row "unicode-angle-sorry-fail" 1 "$M_ESC" 'theorem t : True ∧ False := ⟨trivial, sorry⟩\n'; case_row "unicode-arrow-sorry-fail" 1 "$M_ESC" 'def f := fun (_ : Nat) →sorry\n'
  case_row "unicode-angle-native-decide-fail" 1 "$M_ESC" 'theorem t : 1 = 1 := ⟨native_decide⟩\n'; case_row "unicode-lambda-sorry-fail" 1 "$M_ESC" 'def f := sorryλ x => x\n'
  case_row "unicode-sigma-sorry-fail" 1 "$M_ESC" 'def f := sorryΣ x => x\n'; case_row "unicode-pi-sorry-fail" 1 "$M_ESC" 'def f := sorryΠ x => x\n'
  case_row "guillemet-sorry-fail" 1 "$M_GUIL" 'theorem t : False := by «sorry»\n'; case_row "lone-rguillemet-fail" 1 "$M_GUIL" 'def x» : Nat := 0\n'; case_row "guillemet-dashdash-fail" 1 "$M_GUIL" 'def «--» : Nat := 0\ntheorem t : False := sorry\n'; case_row "guillemet-blockc-fail" 1 "$M_GUIL" 'def «/-» : Nat := 0\ntheorem t : False := sorry\ndef «-/» : Nat := 0\n'; case_row "sorry-fail" 1 "$M_ESC" 'theorem t : False := by sorry\n'; case_row "sorry-col0-fail" 1 "$M_ESC" 'theorem t : False := by\nsorry\n'
  case_row "sorryAx-fail" 1 "$M_ESC" 'theorem t : False := sorryAx False false\n'; case_row "admit-fail" 1 "$M_ESC" 'theorem t : False := by admit\n'
  case_row "axiom-fail" 1 "$M_ESC" 'axiom bad : False\n'; case_row "axiom-multiline-fail" 1 "$M_ESC" 'axiom\n  bad : False\n'
  case_row "native-decide-fail" 1 "$M_ESC" 'theorem t : 1 = 1 := by native_decide\n'; case_row "decide-plus-native-fail" 1 "$M_ESC" 'theorem t : 1 = 1 := by decide +native\n'
  case_row "bv-decide-fail" 1 "$M_ESC" 'theorem t : True := by bv_decide\n'; case_row "unsafe-fail" 1 "$M_ESC" 'unsafe def u : Nat := 0\n'; case_row "unsafeBaseIO-fail" 1 "$M_ESC" 'def u : Nat := unsafeBaseIO (pure 0)\n'; case_row "unsafeCast-fail" 1 "$M_ESC" 'def u : Nat := unsafeCast 0\n'; case_row "ptrAddrUnsafe-fail" 1 "$M_ESC" 'def p (a : Nat) : USize := ptrAddrUnsafe a\n'
  case_row "attr-export-fail" 1 "$M_ATTR" '@[export foo] def f : Nat := 0\n'; case_row "attr-init-fail" 1 "$M_ATTR" '@[init] def f : IO Unit := pure ()\n'
  case_row "attr-spaced-fail" 1 "$M_ATTR" '@ [init] def f : IO Unit := pure ()\n'; case_row "attr-cmd-init-fail" 1 "$M_ATTR" 'attribute [init foo] bar\n'
  case_row "attr-cmd-export-fail" 1 "$M_ATTR" 'attribute [export foo] bar\n'; case_row "attr-cmd-csimp-fail" 1 "$M_ATTR" 'attribute [csimp] bar\n'
  case_row "digit-sorry-fail" 1 "$M_ESC" 'def x := 0sorry\n'; case_row "digit-native-decide-fail" 1 "$M_ESC" 'def x := 0native_decide\n'
  case_row "digit-hash-eval-fail" 1 "$M_ESC" 'def x := 0#eval 1\n'; case_row "ident-hash-eval-fail" 1 "$M_ESC" 'def x := x#eval 1\n'
  case_row "run-tac-fail" 1 "$M_ESC" 'run_tac pure ()\n'; case_row "run-meta-fail" 1 "$M_ESC" 'run_meta pure ()\n'
  case_row "attr-multiline-fail" 1 "$M_ATTR" 'attribute\n  [init foo] bar\n'; case_row "at-multiline-fail" 1 "$M_ATTR" '@\n[init] def f : IO Unit := pure ()\n'
  mkdir -p "$td/shadow/ProvableContractsCore" "$td/shadow/Init"; printf -- '%b' "$lf_ok" > "$td/shadow/lakefile.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/shadow/ProvableContractsCore.lean"; printf -- 'import Init.Evil\n' > "$td/shadow/ProvableContractsCore/A.lean"; printf -- 'axiom bad : False\n' > "$td/shadow/Init/Evil.lean"; run_row "shadow-init-dir-fail" 1 "FAIL: forbidden shadow/toml file" "$td/shadow"
  mkdir -p "$td/shadowsym/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$td/shadowsym/lakefile.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/shadowsym/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/shadowsym/ProvableContractsCore/A.lean"; ln -s "$td/nowhere.lean" "$td/shadowsym/Init.lean"; run_row "shadow-dangling-init-fail" 1 "FAIL: forbidden shadow/toml file" "$td/shadowsym"
  mkdir -p "$td/shadowstd/ProvableContractsCore" "$td/shadowstd/Std"; printf -- '%b' "$lf_ok" > "$td/shadowstd/lakefile.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/shadowstd/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/shadowstd/ProvableContractsCore/A.lean"; run_row "shadow-std-dir-fail" 1 "FAIL: forbidden shadow/toml file" "$td/shadowstd"; mkdir -p "$td/shadowstdfile/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$td/shadowstdfile/lakefile.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/shadowstdfile/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/shadowstdfile/ProvableContractsCore/A.lean"; : > "$td/shadowstdfile/Std.lean"; run_row "shadow-std-file-fail" 1 "FAIL: forbidden shadow/toml file" "$td/shadowstdfile"
  lake_row "lakefile-real-shape-ok" 0 "$M_OK" 'import Lake\nopen Lake DSL\npackage p where\n  leanOptions := #[\n    ⟨`autoImplicit, false⟩\n  ]\n@[default_target]\nlean_lib ProvableContractsCore where\n  srcDir := "."\n@[default_target]\nlean_lib ProvableContracts where\n  srcDir := "."\n@[default_target, test_driver]\nlean_exe test where\n  root := `Test\n  srcDir := "test"\nrequire mathlib from git\n  "https://github.com/leanprover-community/mathlib4" @ "1d042d3e1e93904b24c4fe209c75d2adbb22ee24"\n'
  lake_row "lakefile-eval-fail" 1 "$M_LF" 'import Lake\n#eval 1\n'; lake_row "lakefile-srcdir-fail" 1 "$M_LF" 'import Lake\nlean_lib\n  ProvableContractsCore where\n  srcDir := "../../elsewhere"\n'
  lake_row "lakefile-srcdir-oneline-fail" 1 "$M_LF" 'import Lake\nlean_lib ProvableContractsCore where srcDir := "../x"\n'; lake_row "lakefile-srcdir-trailing-fail" 1 "$M_LF" 'import Lake\nlean_lib ProvableContractsCore where\n  srcDir := "." / "../elsewhere"\n'
  lake_row "lakefile-roots-fail" 1 "$M_LF" 'import Lake\nlean_lib ProvableContractsCore where\n  roots := #[`Evil]\n'; lake_row "lakefile-core-test-srcdir-fail" 1 "$M_LF" 'import Lake\nlean_lib ProvableContractsCore where\n  srcDir := "test"\n'; lake_row "lakefile-target-fail" 1 "$M_LF" "${lf_ok}target evil : Unit := pure ()\n"; lake_row "lakefile-core-no-srcdir-fail" 1 "FAIL: lakefile missing ProvableContractsCore srcDir" 'import Lake\nlean_lib ProvableContractsCore where\n'; lake_row "lakefile-no-core-fail" 1 "FAIL: lakefile missing ProvableContractsCore srcDir" 'import Lake\nlean_lib ProvableContracts where\n  srcDir := "."\n'; lake_row "lakefile-exe-collision-fail" 1 "$M_LF" "${lf_ok}lean_exe ProvableContractsCore where\n  root := \`Evil\n"; lake_row "lakefile-exe-root-fail" 1 "$M_LF" "${lf_ok}lean_exe test where\n  root := \`Evil\n"; lake_row "lakefile-exe-evil-name-fail" 1 "$M_LF" "${lf_ok}lean_exe Evil where\n  root := \`Test\n"; lake_row "lakefile-req-url-fail" 1 "$M_LF" "${lf_ok}require mathlib from git\n  \"https://example.invalid/mathlib4\" @ \"1d042d3e1e93904b24c4fe209c75d2adbb22ee24\"\n"; lake_row "lakefile-short-pin-fail" 1 "$M_LF" "${lf_ok}require mathlib from git\n  \"https://github.com/leanprover-community/mathlib4\" @ \"deadbeef\"\n"; lake_row "lakefile-pkg-opt-fail" 1 "$M_LF" "${lf_ok}package p where\n  moreLeanArgs := #[]\n"
  mkdir -p "$td/nolake/ProvableContractsCore"; printf -- 'import ProvableContractsCore.A\n' > "$td/nolake/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/nolake/ProvableContractsCore/A.lean"; run_row "lakefile-missing-fail" 1 "FAIL: missing/unreadable/symlink" "$td/nolake"; mkdir -p "$td/symlake/ProvableContractsCore"; printf -- 'import ProvableContractsCore.A\n' > "$td/symlake/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/symlake/ProvableContractsCore/A.lean"; printf -- '%b' "$lf_ok" > "$td/symlake/real_lake.lean"; ln -s "$td/symlake/real_lake.lean" "$td/symlake/lakefile.lean"; run_row "symlink-lakefile-fail" 1 "FAIL: missing/unreadable/symlink" "$td/symlake"
  mkdir -p "$td/laketoml/ProvableContractsCore"; printf -- 'import ProvableContractsCore.A\n' > "$td/laketoml/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/laketoml/ProvableContractsCore/A.lean"; printf -- '%b' "$lf_ok" > "$td/laketoml/lakefile.lean"; printf -- 'name = "x"\n' > "$td/laketoml/lakefile.toml"; run_row "lakefile-toml-fail" 1 "FAIL: forbidden shadow/toml file" "$td/laketoml"
  case_row "attr-csimp-fail" 1 "$M_ATTR" '@[csimp] theorem f : 0 = 0 := rfl\n'; case_row "implemented-by-fail" 1 "$M_ESC" '@[implemented_by f] def g : Nat := 0\n'; case_row "extern-fail" 1 "$M_ESC" '@[extern "c_fn"] opaque h : Nat\n'; case_row "ofReduceBool-fail" 1 "$M_ESC" 'theorem t : False := Lean.ofReduceBool\n'
  case_row "trustCompiler-fail" 1 "$M_ESC" 'theorem t : False := Lean.trustCompiler\n'; case_row "ofReduceNat-fail" 1 "$M_ESC" 'theorem t : False := Lean.ofReduceNat\n'; case_row "reduceBool-fail" 1 "$M_ESC" 'def b := Lean.reduceBool\n'; case_row "reduceNat-fail" 1 "$M_ESC" 'def n := Lean.reduceNat\n'; case_row "run-cmd-fail" 1 "$M_ESC" 'run_cmd Lean.addDecl x\n'
  case_row "hash-eval-fail" 1 "$M_ESC" '#eval 1 + 1\n'; case_row "hash-eval-nospace-fail" 1 "$M_ESC" '(0)#eval 1\n'; case_row "initialize-fail" 1 "$M_ESC" 'initialize pure ()\n'; case_row "builtin-init-fail" 1 "$M_ESC" 'builtin_initialize pure ()\n'
  case_row "run-elab-fail" 1 "$M_ESC" 'run_elab pure ()\n'; case_row "elab-fail" 1 "$M_ESC" 'elab "foo" : term => pure ()\n'; case_row "elab-rules-fail" 1 "$M_ESC" 'elab_rules : term | `(0) => pure ()\n'; case_row "macro-fail" 1 "$M_ESC" 'macro "foo" : term => `(0)\n'; case_row "macro-rules-fail" 1 "$M_ESC" 'macro_rules | `(0) => `(1)\n'; case_row "skipKernelTC-fail" 1 "$M_ESC" 'set_option debug.skipKernelTC true\n'
  case_row "mkSorry-fail" 1 "$M_ESC" 'def x := mkSorry\n'; case_row "unterminated-block-comment-fail" 1 "FAIL: unterminated block comment" '/- open comment\naxiom bad : False\n'
  case_row "ident-ascii-boundary-ok" 0 "$M_OK" 'theorem sorry_free : True := trivial\n'; case_row "ident-prefix-underscore-ok" 0 "$M_OK" 'def x_sorry : Nat := 0\n'; case_row "ident-prime-ok" 0 "$M_OK" 'def sorry'\'' : Nat := 0\n'; case_row "ident-unicode-subscript-ok" 0 "$M_OK" 'theorem sorry₁ : True := trivial\n'; case_row "ident-unicode-greek-ok" 0 "$M_OK" 'theorem sorryα : True := trivial\ntheorem αsorry : True := trivial\n'
  mkdir -p "$td/sym/ProvableContractsCore"; printf -- '%b' "$lf_ok" > "$td/sym/lakefile.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/sym/ProvableContractsCore.lean"; ln -s "$td/nonexistent.lean" "$td/sym/ProvableContractsCore/A.lean"; run_row "dangling-symlink-fail" 1 "FAIL: symlinks forbidden" "$td/sym"
  mkdir -p "$td/symdir/ProvableContractsCore" "$td/extdir"; printf -- '%b' "$lf_ok" > "$td/symdir/lakefile.lean"; printf -- 'import Mathlib.Data.Real.Basic\n' > "$td/extdir/Evil.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/symdir/ProvableContractsCore.lean"; printf -- 'theorem t : True := trivial\n' > "$td/symdir/ProvableContractsCore/A.lean"; ln -s "$td/extdir" "$td/symdir/ProvableContractsCore/Sub"; run_row "symlink-subdir-fail" 1 "FAIL: symlinks forbidden" "$td/symdir"
  local real_awk lrc=0 lout="" drout="" drc=0; real_awk="$(command -v awk)"; mkdir -p "$td/no-utf8-bin"
  printf '#!/usr/bin/env bash\ncase "$*" in *-v\\ fname=*) exec "%s" "$@" ;; *) exit 1 ;; esac\n' "$real_awk" > "$td/no-utf8-bin/awk"; chmod +x "$td/no-utf8-bin/awk"
  lout="$(PATH="$td/no-utf8-bin:$PATH" bash "$0" --_internal-test "$td/clean-core" 2>&1)" || lrc=$?; [ "$lrc" -eq 1 ] && printf '%s\n' "$lout" | grep -qF "FAIL: C.UTF-8 locale unavailable" || { echo "SELF-TEST FAIL [locale-probe-fail-closed]: rc=$lrc out=$lout" >&2; return 1; }; pass=$((pass + 1))
  drout="$(bash "$0" 2>&1)" || drc=$?; [ "$drc" -eq 0 ] && printf '%s\n' "$drout" | grep -qF "$M_OK" || { echo "SELF-TEST FAIL [default-dispatch-live]: rc=$drc out=$drout" >&2; return 1; }; pass=$((pass + 1)); mkdir -p "$td/defbad/scripts/ci" "$td/defbad/crates/aprender-contracts-staging/lean/ProvableContractsCore"; cp "$0" "$td/defbad/scripts/ci/ci-check-lean-core-no-mathlib.sh"; printf -- '%b' "$lf_ok" > "$td/defbad/crates/aprender-contracts-staging/lean/lakefile.lean"; printf -- 'import ProvableContractsCore.A\n' > "$td/defbad/crates/aprender-contracts-staging/lean/ProvableContractsCore.lean"; printf -- 'import Mathlib\n' > "$td/defbad/crates/aprender-contracts-staging/lean/ProvableContractsCore/A.lean"; drc=0; drout="$(bash "$td/defbad/scripts/ci/ci-check-lean-core-no-mathlib.sh" 2>&1)" || drc=$?; [ "$drc" -eq 1 ] && printf '%s\n' "$drout" | grep -qF "$M_IMP" || { echo "SELF-TEST FAIL [default-dispatch-bad]: rc=$drc out=$drout" >&2; return 1; }; pass=$((pass + 1))
  [ "$pass" -eq "$expected" ] || { echo "SELF-TEST COUNT MISMATCH: $pass != $expected" >&2; return 1; }
  echo "SELF-TEST PASS ($pass/$expected)"
}

case "${1:-}" in
  --self-test) self_test ;;
  --_internal-test) [ $# -eq 2 ] || exit 2; check_dir "$2" ;;
  "") check_dir "$ROOT/crates/aprender-contracts-staging/lean" ;;
  *) echo "usage: $0 [--self-test]" >&2; exit 2 ;;
esac
