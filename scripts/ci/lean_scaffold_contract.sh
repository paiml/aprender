#!/usr/bin/env bash
# Deterministic Lean 4 contract scaffolder: parses proof_obligations from a YAML
# contract and atomically emits ProvableContracts/Theorems/<Domain>/<Stem>.lean
# plus the root import, formalization, and book stubs.
set -euo pipefail

die() { printf 'lean_scaffold_contract: error: %s\n' "$*" >&2; exit 1; }

_STAGE=""
_SELF_TEST_TMP=""
cleanup() {
  local st="${_STAGE:-}" stmp="${_SELF_TEST_TMP:-}"
  _STAGE=""; _SELF_TEST_TMP=""
  if [ -n "$st" ]; then rm -f -- "$st"; fi
  if [ -n "$stmp" ] && [ "$stmp" != "/" ]; then rm -rf -- "${stmp:?}"; fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

valid_lean_mod() { [[ "$1" =~ ^[A-Z][A-Za-z0-9_]*$ ]]; }

sanitize_doc() {
  printf '%s' "$1" | tr -d '\r\n' | sed 's|/-|/ -|g; s|-/|- /|g'
}

extract_obligations() {
  local yaml_file="$1"
  awk '
    function parse_val(raw,    q, rest, idx, val) {
      sub(/^[[:space:]]+/, "", raw)
      if (substr(raw, 1, 1) == "\"" || substr(raw, 1, 1) == "\047") {
        q = substr(raw, 1, 1)
        rest = substr(raw, 2)
        idx = index(rest, q)
        val = (idx > 0) ? substr(rest, 1, idx - 1) : rest
        if (val ~ /^[[:space:]]*$/) {
          print "blank quoted obligation id" > "/dev/stderr"
          exit 2
        }
        return val
      }
      sub(/(^|[[:space:]]+)#.*$/, "", raw)
      sub(/[[:space:]]+$/, "", raw)
      return raw
    }
    { sub(/\r$/, "") }
    /^proof_obligations:[[:space:]]*(#.*)?$/ {
      in_po=1; item_ind=-1; field_ind=-1; seen_id=0; block_ind=-1; next
    }
    in_po && (/^---([[:space:]]|$)/ || /^[^[:space:]#-]/) {
      in_po=0; block_ind=-1
    }
    !in_po { next }
    /^[[:space:]]*(#.*)?$/ { next }
    {
      match($0, /^[[:space:]]*/); ind=RLENGTH
      line=substr($0, ind+1)
      if (block_ind >= 0) {
        if (ind > block_ind) next
        block_ind = -1
      }
      if ((line ~ /^-[[:space:]]+/ || line == "-") && (item_ind == -1 || ind == item_ind)) {
        item_ind=ind; field_ind=-1; seen_id=0
        if (line ~ /^-[[:space:]]+/) {
          match(line, /^-[[:space:]]+/)
          rest=substr(line, RLENGTH + 1)
          if (rest != "" && rest !~ /^#/) field_ind = ind + RLENGTH
          if (rest ~ /^id:([[:space:]]+|$)/) {
            sub(/^id:[[:space:]]*/, "", rest)
            v = parse_val(rest)
            if (v != "") { print v; seen_id=1 }
          } else if (rest ~ /:[[:space:]]*[|>]([1-9][+-]?|[+-][1-9]?)?[[:space:]]*(#.*)?$/) {
            block_ind = field_ind
          }
        }
        next
      }
      if (item_ind != -1 && ind > item_ind) {
        if (field_ind == -1) field_ind = ind
        if (ind == field_ind) {
          if (!seen_id && line ~ /^id:([[:space:]]+|$)/) {
            rest=line; sub(/^id:[[:space:]]*/, "", rest)
            v = parse_val(rest)
            if (v != "") { print v; seen_id=1 }
          } else if (line ~ /:[[:space:]]*[|>]([1-9][+-]?|[+-][1-9]?)?[[:space:]]*(#.*)?$/) {
            block_ind = ind
          }
        }
      }
    }
  ' < "$yaml_file"
}

to_ident() {
  local raw="$1" out
  out="$(printf '%s' "$raw" | tr '[:upper:]-.' '[:lower:]__' | sed 's/[^a-z0-9_]/_/g; s/__*/_/g; s/^_//; s/_$//')"
  [ -n "$out" ] || die "obligation id produces empty Lean identifier: $raw"
  case "$out" in
    [0-9]*|end|def|theorem|lemma|match|by|where|let|in|if|then|else|do|fun|forall|exists|class|structure|inductive|namespace|open|import|section|variable|axiom|opaque|partial|unsafe|private|protected|instance|deriving|mutual|return|have|show|from|with|for|unless|try|catch|finally|macro|syntax|elab|attribute|example|abbrev|constant|noncomputable|universe|set_option|export|extends|prefix|postfix|infix|infixl|infixr|notation|local|scoped|calc|suffices|nomatch|nofun|prelude|macro_rules|elab_rules|initialize|builtin_initialize|termination_by|decreasing_by)
      out="po_${out}" ;;
  esac
  printf '%s' "$out"
}

generate_lean() {
  local contract="$1" domain="$2" stem="$3" out_file="$4" count="$5"
  shift 5
  local -a raw_ids=("${@:1:$count}")
  local -a thm_ids=("${@:$((count + 1)):$count}")
  local out_dir safe_contract safe_po i
  out_dir="$(dirname -- "$out_file")"
  _STAGE="$(mktemp "$out_dir/.lean-scaffold.lean.XXXXXX")"
  safe_contract="$(sanitize_doc "$contract")"
  {
    printf 'import ProvableContracts.Basic\n\n'
    printf '/-!\n# %s.%s\n\nContract: `%s`\n-/\n\n' "$domain" "$stem" "$safe_contract"
    printf 'namespace ProvableContracts.%s\n\n' "$stem"
    for ((i = 0; i < count; i++)); do
      safe_po="$(sanitize_doc "${raw_ids[$i]}")"
      printf '/-- Proof obligation `%s`. -/\n' "$safe_po"
      printf 'theorem %s : True := by\n  trivial\n\n' "${thm_ids[$i]}"
    done
    printf 'end ProvableContracts.%s\n' "$stem"
  } > "$_STAGE"
  chmod 0644 -- "$_STAGE"
  [ ! -d "$out_file" ] || die "target is a directory: $out_file"
  mv -f -- "$_STAGE" "$out_file"
  _STAGE=""
}

run_self_test() {
  local good empty dup blank_q blank_err out_dir out_txt leaked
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

  ! bash "$0" --contract "$_SELF_TEST_TMP/missing.yaml" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: missing accepted"
  ! bash "$0" --contract "$empty" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: empty accepted"
  ! blank_err="$(bash "$0" --contract "$blank_q" --domain Demo --stem Foo --out-dir "$out_dir" 2>&1)" || die "self-test: blank quoted id accepted"
  grep -qF 'blank quoted obligation id' <<< "$blank_err" || die "self-test: blank quoted id missing diagnostic: $blank_err"
  ! bash "$0" --contract "$good" --domain "../bad" --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: bad domain accepted"
  ! bash "$0" --contract "$good" --domain Demo --stem "bad/stem" --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: bad stem accepted"
  ! bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "" >/dev/null 2>&1 || die "self-test: empty --out-dir accepted"
  ! bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "../bad" >/dev/null 2>&1 || die "self-test: traversal --out-dir accepted"
  ! bash "$0" --contract "$dup" --domain Demo --stem Foo --out-dir "$_SELF_TEST_TMP/never-created" >/dev/null 2>&1 || die "self-test: duplicate id accepted"
  [ ! -e "$_SELF_TEST_TMP/never-created" ] || die "self-test: created --out-dir before validation failed"
  leaked="$(find "$out_dir" -maxdepth 1 -name '.lean-scaffold*' -print)"
  [ -z "$leaked" ] || die "self-test: leaked temp file after failed run: $leaked"

  ln -s "$_SELF_TEST_TMP/dangling-target" "$out_dir/Dangling.lean"
  ! bash "$0" --contract "$good" --domain Demo --stem Dangling --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: dangling symlink overwritten without --force"
  mkdir -p "$out_dir/DirTarget.lean"
  ! bash "$0" --contract "$good" --domain Demo --stem DirTarget --out-dir "$out_dir" --force >/dev/null 2>&1 || die "self-test: directory target accepted with --force"

  out_txt="$(bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir")"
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

  ! bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: overwrite without --force accepted"
  bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir" --force >/dev/null
  printf 'lean_scaffold_contract: self-test ok\n'
}

CONTRACT="" DOMAIN="" STEM="" OUT_DIR="" OUT_DIR_SET=0 FORCE=0 SELF_TEST=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --contract) [ "$#" -ge 2 ] || die "--contract requires a value"; CONTRACT="$2"; shift 2 ;;
    --domain) [ "$#" -ge 2 ] || die "--domain requires a value"; DOMAIN="$2"; shift 2 ;;
    --stem) [ "$#" -ge 2 ] || die "--stem requires a value"; STEM="$2"; shift 2 ;;
    --out-dir) [ "$#" -ge 2 ] && [ -n "$2" ] || die "--out-dir requires a non-empty value"; OUT_DIR="$2"; OUT_DIR_SET=1; shift 2 ;;
    --force) FORCE=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    *) die "unknown argument: $1" ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then run_self_test; exit 0; fi
[ -n "$CONTRACT" ] && [ -f "$CONTRACT" ] && [ -r "$CONTRACT" ] || die "--contract file is required"
valid_lean_mod "$DOMAIN" || die "invalid --domain (expected ^[A-Z][A-Za-z0-9_]*$): $DOMAIN"
valid_lean_mod "$STEM" || die "invalid --stem (expected ^[A-Z][A-Za-z0-9_]*$): $STEM"

PO_RAW="$(extract_obligations "$CONTRACT")" || die "failed to read contract: $CONTRACT"
mapfile -t POS < <(printf '%s\n' "$PO_RAW" | awk 'NF > 0')
[ "${#POS[@]}" -gt 0 ] || die "no proof_obligations found in $CONTRACT (anti-vacuity)"

# Pre-validate all Lean theorem identifiers and duplicates before touching the filesystem.
THMS=()
SEEN=" "
for po_id in "${POS[@]}"; do
  thm="$(to_ident "$po_id")"
  case "$SEEN" in *" $thm "*) die "duplicate theorem identifier '$thm' from '$po_id'" ;; esac
  SEEN="${SEEN}${thm} "
  THMS+=("$thm")
done

if [ "$OUT_DIR_SET" -eq 0 ]; then
  OUT_DIR="crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/$DOMAIN"
fi
case "$OUT_DIR" in *$'\n'*) die "newline in --out-dir not supported" ;; esac
case "/$OUT_DIR/" in */../*) die "path traversal not allowed in --out-dir: $OUT_DIR" ;; esac
case "$OUT_DIR" in /*) _OUT_TARGET="$OUT_DIR" ;; *) _OUT_TARGET="./$OUT_DIR" ;; esac
# OUT_DIR validated non-empty, no newline, no '..' path components
# bashrs disable-next-line=SEC010
mkdir -p -- "$_OUT_TARGET"
# bashrs disable-next-line=SEC010
_OUT_CANON="$(CDPATH='' cd -- "$_OUT_TARGET" && pwd -P)" || die "invalid --out-dir: $OUT_DIR"
OUT_DIR="$_OUT_CANON"
TARGET="$OUT_DIR/$STEM.lean"
[ ! -d "$TARGET" ] || die "target is a directory: $TARGET"
if [ -e "$TARGET" ] || [ -L "$TARGET" ]; then
  [ "$FORCE" -eq 1 ] || die "target already exists (use --force): $TARGET"
fi

generate_lean "$CONTRACT" "$DOMAIN" "$STEM" "$TARGET" "${#POS[@]}" "${POS[@]}" "${THMS[@]}"
printf 'wrote: %s (%d obligations)\n' "$TARGET" "${#POS[@]}"
printf 'import: import ProvableContracts.Theorems.%s.%s\n' "$DOMAIN" "$STEM"
printf 'formalization: - module: ProvableContracts/Theorems/%s/%s.lean\n' "$DOMAIN" "$STEM"
printf 'book: **`ProvableContracts.Theorems.%s.%s`** (`%s`)\n' "$DOMAIN" "$STEM" "$CONTRACT"
