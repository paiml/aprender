#!/usr/bin/env bash
# check_bio_contracts.sh - zero-dependency verifier for contracts/bio/*.yaml
# (APR-BIO-NB-001 Part I section 8.3, initial BIO-*-001 provable contracts).
#
# Checks:
#   1. Anti-vacuity: contracts/bio/ holds all 10 required bio-*-v1.yaml files.
#   2. Every contract has a unique BIO-*-NNN contract_id, non-empty version,
#      statement, checked_by, planted_defect and falsification_tests, and no
#      tab indentation.
#   3. Every bound_modules path exists in the repository.
#
# Usage: check_bio_contracts.sh [--self-test]
#   (no args)     live check of the repository's contracts/bio/
#   --self-test   positive fixture plus negative fixtures, each asserting the
#                 exact error substring it must produce
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="$ROOT/contracts/bio"

# "<CONTRACT_ID> <file>" for each of the 10 required contracts.
REQUIRED=(
  "BIO-RT-001 bio-rt-v1.yaml"
  "BIO-BGZF-001 bio-bgzf-v1.yaml"
  "BIO-STRICT-001 bio-strict-v1.yaml"
  "BIO-ALLOC-001 bio-alloc-v1.yaml"
  "BIO-DET-001 bio-det-v1.yaml"
  "BIO-PACK-001 bio-pack-v1.yaml"
  "BIO-KMER-001 bio-kmer-v1.yaml"
  "BIO-CSR-001 bio-csr-v1.yaml"
  "BIO-REFUSE-001 bio-refuse-v1.yaml"
  "BIO-NONET-001 bio-nonet-v1.yaml"
)

ERRS=0
SEEN=""
CHECKED=0
PASS=0
TOTAL=0

fail() {
  echo "FAIL: $*" >&2
  ERRS=$((ERRS + 1))
}

# Emits: TAB<TAB>lineno for tab-indented lines; KEY<TAB>name<TAB>value for
# top-level keys; FT<TAB>item for falsification_tests items; BM<TAB>path for
# bound_modules items.
parse_contract() {
  awk '
    /^ *\t/ { print "TAB\t" NR }
    /^[a-z_]+:/ {
      cur = $0; sub(/:.*/, "", cur)
      val = $0; sub(/^[a-z_]+: */, "", val); gsub(/^"|"$/, "", val)
      print "KEY\t" cur "\t" val
      next
    }
    /^  - / {
      item = $0; sub(/^  - */, "", item)
      if (cur == "falsification_tests") print "FT\t" item
      if (cur == "bound_modules") print "BM\t" item
    }
  ' "$1"
}

check_file() {
  local file="$1" name kind a b parsed tab_line="" ft=0 k id
  local -A f=()
  name="$(basename "$file")"
  parsed="$(parse_contract "$file")"
  while IFS=$'\t' read -r kind a b; do
    case "$kind" in
      TAB)
        if [[ -z "$tab_line" ]]; then tab_line="$a"; fi
        ;;
      KEY)
        f["$a"]="$b"
        ;;
      FT)
        ft=$((ft + 1))
        ;;
      BM)
        if [[ ! -e "$ROOT/$a" ]]; then
          fail "$name: bound_modules path does not exist: $a"
        fi
        ;;
    esac
  done <<< "$parsed"

  if [[ -n "$tab_line" ]]; then
    fail "$name: tab indentation at line $tab_line"
  fi
  for k in version statement checked_by planted_defect; do
    if [[ -z "${f[$k]:-}" ]]; then
      fail "$name: $k is empty or missing"
    fi
  done
  if (( ft == 0 )); then
    fail "$name: falsification_tests is empty or missing"
  fi
  id="${f[contract_id]:-}"
  if [[ ! "$id" =~ ^BIO-[A-Z]+-[0-9]{3}$ ]]; then
    fail "$name: contract_id is not BIO-*-NNN: '$id'"
  fi
  if [[ " $SEEN " == *" $id "* ]]; then
    fail "$name: duplicate contract_id $id"
  fi
  SEEN="$SEEN $id"
  CHECKED=$((CHECKED + 1))
  return 0
}

# check_contracts DIR - returns 0 only when DIR passes every check.
check_contracts() {
  local dir="$1" entry id file f
  local -a files=()
  ERRS=0
  SEEN=""
  CHECKED=0
  if [[ ! -d "$dir" ]]; then
    fail "contract directory missing: $dir"
    return 1
  fi
  for f in "$dir"/bio-*-v1.yaml; do
    if [[ -f "$f" ]]; then
      files+=("$f")
    fi
  done
  if (( ${#files[@]} == 0 )); then
    fail "found 0 bio-*-v1.yaml files in $dir"
    return 1
  fi
  for entry in "${REQUIRED[@]}"; do
    id="${entry%% *}"
    file="${entry#* }"
    if [[ ! -f "$dir/$file" ]]; then
      fail "required contract missing: $file ($id)"
    fi
  done
  for f in "${files[@]}"; do
    check_file "$f"
  done
  [[ $ERRS -eq 0 ]]
}

assert_passes() {
  local label="$1" dir="$2" out
  TOTAL=$((TOTAL + 1))
  if out=$(check_contracts "$dir" 2>&1); then
    PASS=$((PASS + 1))
    echo "ok   $label"
  else
    echo "FAIL $label: expected pass"
    printf '%s\n' "$out" | sed 's/^/     /'
  fi
}

# assert_fails LABEL WANT_SUBSTRING DIR
assert_fails() {
  local label="$1" want="$2" dir="$3" out rc=0
  TOTAL=$((TOTAL + 1))
  out=$(check_contracts "$dir" 2>&1) || rc=$?
  if [[ $rc -ne 0 && "$out" == *"$want"* ]]; then
    PASS=$((PASS + 1))
    echo "ok   $label"
  else
    echo "FAIL $label: want rc!=0 and message containing '$want', got rc=$rc"
    printf '%s\n' "$out" | sed 's/^/     /'
  fi
}

# fixture - fresh mktemp directory under $T holding a copy of the valid base
# set; prints its path. $T is removed by the EXIT trap.
fixture() {
  local d
  d="$(mktemp -d "$T/fx.XXXXXX")"
  cp -a "$T/base/." "$d/"
  printf '%s\n' "$d"
}

self_test() {
  local entry file d
  T="$(mktemp -d)"
  if [[ -z "$T" || ! -d "$T" ]]; then
    echo "FAIL: mktemp -d produced no directory" >&2
    return 1
  fi
  trap 'if [[ -n "$T" && -d "$T" ]]; then rm -rf "$T"; fi' EXIT
  mkdir -p "$T/base"
  for entry in "${REQUIRED[@]}"; do
    file="${entry#* }"
    if [[ -f "$DIR/$file" ]]; then
      cp "$DIR/$file" "$T/base/"
    fi
  done

  assert_passes "positive: 10 valid contracts pass" "$(fixture)"

  assert_fails "missing dir" "contract directory missing" "$T/no-such-dir"

  mkdir -p "$T/empty"
  assert_fails "zero bio-*-v1.yaml files" "found 0 bio-*-v1.yaml files" "$T/empty"

  d="$(fixture)"
  rm "$d/bio-kmer-v1.yaml"
  assert_fails "missing one of the 10 contracts" "required contract missing: bio-kmer-v1.yaml" "$d"

  d="$(fixture)"
  sed -i 's/^contract_id: BIO-CSR-001$/contract_id: BIO-KMER-001/' "$d/bio-csr-v1.yaml"
  assert_fails "duplicate contract_id" "duplicate contract_id BIO-KMER-001" "$d"

  d="$(fixture)"
  sed -i '/^planted_defect:/d' "$d/bio-pack-v1.yaml"
  assert_fails "missing planted_defect" "planted_defect is empty or missing" "$d"

  d="$(fixture)"
  sed -i '/^falsification_tests:/,$d' "$d/bio-det-v1.yaml"
  printf 'falsification_tests:\n' >> "$d/bio-det-v1.yaml"
  assert_fails "empty falsification_tests" "falsification_tests is empty or missing" "$d"

  d="$(fixture)"
  sed -i 's|^  - crates/|  - crates/no-such-dir/|' "$d/bio-bgzf-v1.yaml"
  assert_fails "nonexistent bound_modules path" "bound_modules path does not exist: crates/no-such-dir/" "$d"

  d="$(fixture)"
  printf '\tnote: tab-indented line\n' >> "$d/bio-nonet-v1.yaml"
  assert_fails "tab indentation" "tab indentation at line" "$d"

  echo "self-test: $PASS/$TOTAL passed"
  [[ $PASS -eq $TOTAL ]]
}

main() {
  case "${1:-}" in
    --self-test)
      self_test
      ;;
    "")
      if check_contracts "$DIR"; then
        echo "PASS: ${#REQUIRED[@]}/${#REQUIRED[@]} required contracts present; $CHECKED contract file(s) checked in $DIR"
      else
        echo "FAIL: bio contract check failed with $ERRS error(s)" >&2
        exit 1
      fi
      ;;
    *)
      echo "usage: $0 [--self-test]" >&2
      exit 2
      ;;
  esac
}

main "$@"
