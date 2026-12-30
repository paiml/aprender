#!/usr/bin/env bash
# Non-vacuous self-test suite for scripts/ci/lean_scaffold_contract.sh.
set -euo pipefail

die() { printf 'lean_scaffold_contract_test: error: %s\n' "$*" >&2; exit 1; }

_SELF_TEST_TMP=""
cleanup() {
  local stmp="${_SELF_TEST_TMP:-}"
  _SELF_TEST_TMP=""
  if [ -n "$stmp" ] && [ "$stmp" != "/" ]; then rm -rf -- "${stmp:?}"; fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

_SELF_REAL="$(readlink -f -- "$0")" || die "cannot resolve test script path: $0"
_SELF_DIR="${_SELF_REAL%/*}"
TARGET_BIN="${1:-${_SELF_DIR%/*}/ci/lean_scaffold_contract.sh}"

_SELF_TEST_TMP="$(mktemp -d)"
[ -n "$_SELF_TEST_TMP" ] && [ "$_SELF_TEST_TMP" != "/" ] || die "mktemp failed"

good="$_SELF_TEST_TMP/good-v1.yaml"
cat > "$good" <<'YAML'
metadata:
  version: 1.0.0
proof_obligations:
- metadata:
    id: NESTED-BOGUS
  id: REAL-AFTER-NESTED # inline comment
- description: |
    id: BLOCK-BOGUS
  id: REAL-AFTER-BLOCK
- id: # comment-only
  type: invariant
- type: invariant
  id: 002-DIGIT
- id: "PO #3"
- id: "DOC-/-SAFE"
- id: export
---
- id: AFTER-DOC-SEP
YAML
empty="$_SELF_TEST_TMP/empty-v1.yaml"
printf 'metadata:\n  version: 1.0.0\n' > "$empty"
dup="$_SELF_TEST_TMP/dup-v1.yaml"
printf 'proof_obligations:\n- id: A-1\n- id: a_1\n' > "$dup"
blank_q="$_SELF_TEST_TMP/blank-v1.yaml"
printf 'proof_obligations:\n- id: VALID-1\n- id: "   "\n' > "$blank_q"
out_dir="$_SELF_TEST_TMP/out"; mkdir -p "$out_dir"

! bash -- "$TARGET_BIN" --contract "$_SELF_TEST_TMP/missing.yaml" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: missing accepted"
! bash -- "$TARGET_BIN" --contract "$empty" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: empty accepted"
! blank_err="$(bash -- "$TARGET_BIN" --contract "$blank_q" --domain Demo --stem Foo --out-dir "$out_dir" 2>&1)" || die "self-test: blank quoted id accepted"
grep -qF 'blank quoted obligation id' <<< "$blank_err" || die "self-test: blank quoted id missing diagnostic: $blank_err"
! bash -- "$TARGET_BIN" --contract "$good" --domain "../bad" --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: bad domain accepted"
! bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem "bad/stem" --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: bad stem accepted"
! bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem Foo --out-dir "" >/dev/null 2>&1 || die "self-test: empty --out-dir accepted"
! bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem Foo --out-dir "../bad" >/dev/null 2>&1 || die "self-test: traversal --out-dir accepted"
! bash -- "$TARGET_BIN" --contract "$dup" --domain Demo --stem Foo --out-dir "$_SELF_TEST_TMP/never-created" >/dev/null 2>&1 || die "self-test: duplicate id accepted"
[ ! -e "$_SELF_TEST_TMP/never-created" ] || die "self-test: created --out-dir before validation failed"
leaked="$(find "$out_dir" -maxdepth 1 -name '.lean-scaffold*' -print)"
[ -z "$leaked" ] || die "self-test: leaked temp file after failed run: $leaked"

ln -s "$_SELF_TEST_TMP/dangling-target" "$out_dir/Dangling.lean"
! bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem Dangling --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: dangling symlink overwritten without --force"
mkdir -p "$out_dir/DirTarget.lean"
! bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem DirTarget --out-dir "$out_dir" --force >/dev/null 2>&1 || die "self-test: directory target accepted with --force"

out_txt="$(bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir")"
grep -qF 'import: import ProvableContracts.Theorems.Demo.Foo' <<< "$out_txt" || die "self-test: missing import line"
grep -qF 'formalization: - module: ProvableContracts/Theorems/Demo/Foo.lean' <<< "$out_txt" || die "self-test: missing formalization line"
grep -qF 'book: **`ProvableContracts.Theorems.Demo.Foo`**' <<< "$out_txt" || die "self-test: missing book line"
grep -qF 'theorem real_after_nested' "$out_dir/Foo.lean" || die "self-test: missing real_after_nested"
grep -qF 'theorem real_after_block' "$out_dir/Foo.lean" || die "self-test: missing real_after_block"
grep -qF 'theorem po_002_digit' "$out_dir/Foo.lean" || die "self-test: missing po_002_digit"
grep -qF 'theorem po_3' "$out_dir/Foo.lean" || die "self-test: missing quoted # id po_3"
grep -qF 'theorem doc_safe' "$out_dir/Foo.lean" || die "self-test: missing doc_safe"
! grep -qF 'DOC-/-SAFE' "$out_dir/Foo.lean" || die "self-test: unsanitized doc comment"
grep -qF 'theorem po_export' "$out_dir/Foo.lean" || die "self-test: missing keyword-escaped po_export"
! grep -qF 'nested_bogus' "$out_dir/Foo.lean" || die "self-test: extracted nested id"
! grep -qF 'block_bogus' "$out_dir/Foo.lean" || die "self-test: extracted block-scalar id"
! grep -qF 'theorem comment' "$out_dir/Foo.lean" || die "self-test: extracted comment-only id"
! grep -qF 'after_doc_sep' "$out_dir/Foo.lean" || die "self-test: extracted id after ---"

! bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: overwrite without --force accepted"
bash -- "$TARGET_BIN" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir" --force >/dev/null
printf 'lean_scaffold_contract: self-test ok\n'
