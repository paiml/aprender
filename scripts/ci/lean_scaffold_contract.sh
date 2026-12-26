#!/usr/bin/env bash
# Deterministic Lean 4 contract scaffolder: parses proof_obligations from a YAML
# contract and atomically emits ProvableContracts/Theorems/<Domain>/<Stem>.lean
# plus the root import, formalization, and book stubs.
set -euo pipefail

die() { printf 'lean_scaffold_contract: error: %s\n' "$*" >&2; exit 1; }

valid_lean_mod() { [[ "$1" =~ ^[A-Z][A-Za-z0-9_]*$ ]]; }

extract_obligations() {
  local yaml_file="$1"
  awk '
    { sub(/\r$/, "") }
    /^proof_obligations:[[:space:]]*(#.*)?$/ { in_po=1; item_ind=-1; next }
    in_po && /^[^[:space:]#-]/ { in_po=0 }
    !in_po { next }
    /^[[:space:]]*(#.*)?$/ { next }
    {
      match($0, /^[[:space:]]*/); ind=RLENGTH
      line=substr($0, ind+1)
      if (line ~ /^-[[:space:]]*/ && (item_ind == -1 || ind == item_ind)) {
        item_ind=ind
        rest=line; sub(/^-[[:space:]]*/, "", rest)
        if (rest ~ /^id:[[:space:]]*/) {
          sub(/^id:[[:space:]]*/, "", rest)
          sub(/[[:space:]]+#.*$/, "", rest)
          gsub(/^[[:space:]"'\'']+|[[:space:]"'\'']+$/, "", rest)
          if (rest != "") print rest
        }
        next
      }
      if (item_ind != -1 && ind > item_ind && ind <= item_ind + 4 && line ~ /^id:[[:space:]]*/) {
        rest=line; sub(/^id:[[:space:]]*/, "", rest)
        sub(/[[:space:]]+#.*$/, "", rest)
        gsub(/^[[:space:]"'\'']+|[[:space:]"'\'']+$/, "", rest)
        if (rest != "") print rest
      }
    }
  ' "$yaml_file"
}

to_ident() {
  local raw="$1" out
  out="$(printf '%s' "$raw" | tr '[:upper:]-.' '[:lower:]__' | sed 's/[^a-z0-9_]/_/g; s/__*/_/g; s/^_//; s/_$//')"
  [ -n "$out" ] || die "obligation id produces empty Lean identifier: $raw"
  case "$out" in [0-9]*) out="po_${out}" ;; esac
  printf '%s' "$out"
}

generate_lean() {
  local contract="$1" domain="$2" stem="$3" out_file="$4"
  shift 4
  local stage
  stage="$(mktemp "$(dirname "$out_file")/.lean-scaffold-XXXXXX.lean")"
  trap 'rm -f "${stage:-}"' RETURN
  {
    printf 'import ProvableContracts.Basic\n\n'
    printf '/-!\n# %s.%s\n\nContract: `%s`\n-/\n\n' "$domain" "$stem" "$contract"
    printf 'namespace ProvableContracts.%s\n\n' "$stem"
    local po_id thm seen=" "
    for po_id in "$@"; do
      thm="$(to_ident "$po_id")"
      case "$seen" in *" $thm "*) die "duplicate theorem identifier '$thm' from '$po_id'" ;; esac
      seen="${seen}${thm} "
      printf '/-- Proof obligation `%s`. -/\n' "$po_id"
      printf 'theorem %s : True := by\n  trivial\n\n' "$thm"
    done
    printf 'end ProvableContracts.%s\n' "$stem"
  } > "$stage"
  chmod 0644 "$stage"
  mv -f "$stage" "$out_file"
  stage=""
}

run_self_test() {
  local tmp good empty dup out_dir out_txt
  tmp="$(mktemp -d)"
  [ -n "$tmp" ] && [ "$tmp" != "/" ] || die "mktemp failed"
  trap '[ -n "${tmp:-}" ] && [ "${tmp:-}" != "/" ] && rm -rf "$tmp"' EXIT

  good="$tmp/good-v1.yaml"
  cat > "$good" <<'YAML'
metadata:
  version: 1.0.0
proof_obligations:
- id: DEMO-INV-001 # inline comment
  type: invariant
- type: invariant
  id: 002-DIGIT
YAML
  empty="$tmp/empty-v1.yaml"
  printf 'metadata:\n  version: 1.0.0\n' > "$empty"
  dup="$tmp/dup-v1.yaml"
  printf 'proof_obligations:\n- id: A-1\n- id: a_1\n' > "$dup"
  out_dir="$tmp/out"; mkdir -p "$out_dir"

  ! bash "$0" --contract "$tmp/missing.yaml" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: missing accepted"
  ! bash "$0" --contract "$empty" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: empty accepted"
  ! bash "$0" --contract "$good" --domain "../bad" --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: bad domain accepted"
  ! bash "$0" --contract "$good" --domain Demo --stem "bad/stem" --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: bad stem accepted"
  ! bash "$0" --contract "$dup" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: duplicate id accepted"

  out_txt="$(bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir")"
  grep -qF 'import: import ProvableContracts.Theorems.Demo.Foo' <<< "$out_txt" || die "self-test: missing import line"
  grep -qF 'formalization: - module: ProvableContracts/Theorems/Demo/Foo.lean' <<< "$out_txt" || die "self-test: missing formalization line"
  grep -qF 'book: **`ProvableContracts.Theorems.Demo.Foo`**' <<< "$out_txt" || die "self-test: missing book line"
  grep -qF 'theorem demo_inv_001' "$out_dir/Foo.lean" || die "self-test: missing demo_inv_001"
  grep -qF 'theorem po_002_digit' "$out_dir/Foo.lean" || die "self-test: missing po_002_digit"

  ! bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir" >/dev/null 2>&1 || die "self-test: overwrite without --force accepted"
  bash "$0" --contract "$good" --domain Demo --stem Foo --out-dir "$out_dir" --force >/dev/null
  printf 'lean_scaffold_contract: self-test ok (7 checks passed)\n'
}

CONTRACT="" DOMAIN="" STEM="" OUT_DIR="" FORCE=0 SELF_TEST=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --contract) [ "$#" -ge 2 ] || die "--contract requires a value"; CONTRACT="$2"; shift 2 ;;
    --domain) [ "$#" -ge 2 ] || die "--domain requires a value"; DOMAIN="$2"; shift 2 ;;
    --stem) [ "$#" -ge 2 ] || die "--stem requires a value"; STEM="$2"; shift 2 ;;
    --out-dir) [ "$#" -ge 2 ] || die "--out-dir requires a value"; OUT_DIR="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    *) die "unknown argument: $1" ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then run_self_test; exit 0; fi
[ -n "$CONTRACT" ] && [ -f "$CONTRACT" ] || die "--contract file is required"
valid_lean_mod "$DOMAIN" || die "invalid --domain (expected ^[A-Z][A-Za-z0-9_]*$): $DOMAIN"
valid_lean_mod "$STEM" || die "invalid --stem (expected ^[A-Z][A-Za-z0-9_]*$): $STEM"

mapfile -t POS < <(extract_obligations "$CONTRACT")
[ "${#POS[@]}" -gt 0 ] || die "no proof_obligations found in $CONTRACT (anti-vacuity)"
[ -n "$OUT_DIR" ] || OUT_DIR="crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/$DOMAIN"
[ -n "$OUT_DIR" ] || die "invalid --out-dir: empty"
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
[ ! -e "$TARGET" ] || [ "$FORCE" -eq 1 ] || die "target already exists (use --force): $TARGET"

generate_lean "$CONTRACT" "$DOMAIN" "$STEM" "$TARGET" "${POS[@]}"
printf 'wrote: %s (%d obligations)\n' "$TARGET" "${#POS[@]}"
printf 'import: import ProvableContracts.Theorems.%s.%s\n' "$DOMAIN" "$STEM"
printf 'formalization: - module: ProvableContracts/Theorems/%s/%s.lean\n' "$DOMAIN" "$STEM"
printf 'book: **`ProvableContracts.Theorems.%s.%s`** (`%s`)\n' "$DOMAIN" "$STEM" "$CONTRACT"
