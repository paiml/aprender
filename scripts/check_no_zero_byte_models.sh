#!/usr/bin/env bash
# check_no_zero_byte_models.sh — reject unlabelled 0-byte model fixtures (#10167, STRANGER-READY-001).
#
# Checks every checked-in *.gguf, *.apr, and *.safetensors file:
#   - Fails if zero model files are found (anti-vacuity).
#   - Fails if any 0-byte model file does NOT use the explicit negative-fixture
#     prefix `invalid_empty_` in its basename.
#
# Usage:
#   bash scripts/check_no_zero_byte_models.sh [--root DIR]
#   bash scripts/check_no_zero_byte_models.sh --self-test
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF_TEST=0
CUSTOM_ROOT=0

while [ $# -gt 0 ]; do
  case "$1" in
    --root)
      if [ $# -lt 2 ]; then
        printf 'check_no_zero_byte_models: --root requires a path\n' >&2
        exit 2
      fi
      ROOT="$2"
      CUSTOM_ROOT=1
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      printf 'check_no_zero_byte_models: unknown argument: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done

list_model_files() {
  local dir="$1"
  local use_git="$2"
  if [ "$use_git" -eq 1 ] && git -C "$dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$dir" ls-files -- '*.gguf' '*.apr' '*.safetensors'
  else
    (
      cd "$dir" || exit 1
      find . -path './.git' -prune -o -type f \( -name '*.gguf' -o -name '*.apr' -o -name '*.safetensors' \) -print | sed 's|^\./||'
    )
  fi
}

check_tree() {
  local dir="$1"
  local use_git="$2"
  local total=0
  local bad=0
  local rel full base

  if [ ! -d "$dir" ]; then
    printf 'FAIL  missing directory: %s\n' "$dir" >&2
    return 1
  fi

  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    full="$dir/$rel"
    [ -f "$full" ] || continue
    total=$((total + 1))
    if [ ! -s "$full" ]; then
      base="${full##*/}"
      case "$base" in
        invalid_empty_*) ;;
        *)
          printf 'FAIL  0-byte model fixture without invalid_empty_ prefix: %s\n' "$rel" >&2
          bad=$((bad + 1))
          ;;
      esac
    fi
  done < <(list_model_files "$dir" "$use_git")

  if [ "$total" -eq 0 ]; then
    printf 'FAIL  anti-vacuity: zero *.gguf/*.apr/*.safetensors files found under %s\n' "$dir" >&2
    return 1
  fi
  if [ "$bad" -ne 0 ]; then
    printf 'FAIL  %s unlabelled 0-byte model file(s) found (checked %s)\n' "$bad" "$total" >&2
    return 1
  fi
  printf 'PASS  no unlabelled 0-byte model fixtures (%s model files checked)\n' "$total"
  return 0
}

if [ "$SELF_TEST" -eq 1 ]; then
  st=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/apr-zero-byte-models-st.XXXXXX")
  cleanup_st() {
    if [ -n "${st:-}" ] && [ "$st" != "/" ]; then
      rm -rf -- "${st:?}"
    fi
  }
  trap cleanup_st EXIT

  # Case 1: non-empty model + explicitly named invalid_empty_ negative fixture -> PASS
  mkdir -p "$st/good"
  printf 'GGUF' > "$st/good/real.gguf"
  : > "$st/good/invalid_empty_mock.gguf"
  if ! check_tree "$st/good" 0 >/dev/null; then
    printf 'FAIL  self-test case 1: good tree failed\n' >&2
    exit 1
  fi

  # Case 2: unlabelled 0-byte .gguf -> FAIL
  mkdir -p "$st/bad_gguf"
  printf 'GGUF' > "$st/bad_gguf/real.gguf"
  : > "$st/bad_gguf/stub.gguf"
  if check_tree "$st/bad_gguf" 0 >/dev/null 2>&1; then
    printf 'FAIL  self-test case 2: unlabelled 0-byte .gguf was not rejected\n' >&2
    exit 1
  fi

  # Case 3: unlabelled 0-byte .apr -> FAIL
  mkdir -p "$st/bad_apr"
  : > "$st/bad_apr/stub.apr"
  if check_tree "$st/bad_apr" 0 >/dev/null 2>&1; then
    printf 'FAIL  self-test case 3: unlabelled 0-byte .apr was not rejected\n' >&2
    exit 1
  fi

  # Case 4: unlabelled 0-byte .safetensors -> FAIL
  mkdir -p "$st/bad_st"
  : > "$st/bad_st/stub.safetensors"
  if check_tree "$st/bad_st" 0 >/dev/null 2>&1; then
    printf 'FAIL  self-test case 4: unlabelled 0-byte .safetensors was not rejected\n' >&2
    exit 1
  fi

  # Case 5: empty directory -> FAIL (anti-vacuity)
  mkdir -p "$st/empty"
  if check_tree "$st/empty" 0 >/dev/null 2>&1; then
    printf 'FAIL  self-test case 5: empty tree was not rejected (anti-vacuity)\n' >&2
    exit 1
  fi

  printf 'PASS  check_no_zero_byte_models.sh --self-test (5/5 cases)\n'
  exit 0
fi

use_git=1
if [ "$CUSTOM_ROOT" -eq 1 ]; then
  use_git=0
fi
check_tree "$ROOT" "$use_git"
