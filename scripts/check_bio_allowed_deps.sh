#!/usr/bin/env bash
# Positive dependency allowlist, zero-unsafe, and no-network gate for crates/aprender-bio
# (APR-BIO-NB-001 Part I §4.1 BIO-DEPS-001 & §8.3 BIO-NONET-001).
#
# Usage:
#   scripts/check_bio_allowed_deps.sh [--self-test] [--allowlist PATH] [--src-dir PATH]
#                                     [--manifest PATH] [--tree-file PATH]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ALLOWLIST="${REPO_ROOT}/crates/aprender-bio/allowed-deps.txt"
SRC_DIR="${REPO_ROOT}/crates/aprender-bio/src"
MANIFEST="${REPO_ROOT}/crates/aprender-bio/Cargo.toml"
TREE_FILE=""
RUN_SELF_TEST=0

usage() {
  cat <<'EOF'
Usage: scripts/check_bio_allowed_deps.sh [OPTIONS]
  --self-test        Run built-in failure-mode and anti-vacuity self-tests
  --allowlist PATH   Path to allowed-deps.txt (default: crates/aprender-bio/allowed-deps.txt)
  --src-dir PATH     Path to aprender-bio/src (default: crates/aprender-bio/src)
  --manifest PATH    Path to aprender-bio/Cargo.toml (default: crates/aprender-bio/Cargo.toml)
  --tree-file PATH   Read pre-captured `cargo tree` output from PATH instead of invoking cargo
  -h, --help         Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --self-test)
      RUN_SELF_TEST=1
      shift
      ;;
    --allowlist)
      [ "$#" -ge 2 ] || { echo "ERROR: --allowlist requires a path" >&2; exit 2; }
      ALLOWLIST="$2"
      shift 2
      ;;
    --src-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --src-dir requires a path" >&2; exit 2; }
      SRC_DIR="$2"
      shift 2
      ;;
    --manifest)
      [ "$#" -ge 2 ] || { echo "ERROR: --manifest requires a path" >&2; exit 2; }
      MANIFEST="$2"
      shift 2
      ;;
    --tree-file)
      [ "$#" -ge 2 ] || { echo "ERROR: --tree-file requires a path" >&2; exit 2; }
      TREE_FILE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

check_allowlist_and_tree() {
  local allowlist_path="$1"
  local tree_path="$2"

  if [ ! -f "$allowlist_path" ]; then
    echo "FAIL: allowlist not found: ${allowlist_path}" >&2
    return 1
  fi
  if [ ! -f "$tree_path" ]; then
    echo "FAIL: cargo tree input not found: ${tree_path}" >&2
    return 1
  fi

  awk '
    BEGIN { allow_count = 0; tree_count = 0; saw_root = 0; bad = 0 }
    FNR == NR {
      line = $0
      sub(/#.*/, "", line)
      gsub(/^[ \t]+|[ \t]+$/, "", line)
      if (line != "") {
        allowed[line] = 1
        allow_count++
      }
      next
    }
    {
      line = $0
      gsub(/^[ \t]+|[ \t]+$/, "", line)
      if (line == "") next
      split(line, parts, /[ \t]+/)
      crate = parts[1]
      if (crate == "") next
      tree_count++
      if (crate == "aprender-bio") saw_root = 1
      if (!(crate in allowed)) {
        printf "FAIL: unlisted dependency in aprender-bio closure: %s\n", crate > "/dev/stderr"
        bad++
      }
    }
    END {
      if (allow_count == 0) {
        print "FAIL: allowlist is empty (anti-vacuity)" > "/dev/stderr"
        exit 1
      }
      if (tree_count == 0) {
        print "FAIL: cargo tree produced zero crates (anti-vacuity)" > "/dev/stderr"
        exit 1
      }
      if (saw_root == 0) {
        print "FAIL: cargo tree output did not include root crate aprender-bio" > "/dev/stderr"
        exit 1
      }
      if (bad > 0) {
        exit 1
      }
    }
  ' "$allowlist_path" "$tree_path"
}

check_no_network_and_safety() {
  local src_dir="$1"
  local manifest_path="$2"

  if [ ! -d "$src_dir" ]; then
    echo "FAIL: source directory not found: ${src_dir}" >&2
    return 1
  fi
  if [ ! -f "$manifest_path" ]; then
    echo "FAIL: manifest not found: ${manifest_path}" >&2
    return 1
  fi

  local lib_rs="${src_dir}/lib.rs"
  if [ ! -f "$lib_rs" ]; then
    echo "FAIL: lib.rs not found: ${lib_rs}" >&2
    return 1
  fi

  if ! awk '
    /^[ \t]*#!\[forbid\(unsafe_code\)\]/ { found = 1 }
    END { exit(found ? 0 : 1) }
  ' "$lib_rs"; then
    echo "FAIL: ${lib_rs} is missing #![forbid(unsafe_code)]" >&2
    return 1
  fi

  if ! awk '
    /^[ \t]*\[lints\][ \t]*$/ { in_lints = 1; next }
    /^[ \t]*\[/ { in_lints = 0 }
    in_lints && /^[ \t]*workspace[ \t]*=[ \t]*true([ \t#].*)?$/ { ok = 1 }
    END { exit(ok ? 0 : 1) }
  ' "$manifest_path"; then
    echo "FAIL: ${manifest_path} is missing [lints] workspace = true" >&2
    return 1
  fi

  local rs_files=()
  while IFS= read -r f; do
    rs_files+=("$f")
  done < <(find "$src_dir" -type f -name '*.rs' | LC_ALL=C sort)

  if [ "${#rs_files[@]}" -eq 0 ]; then
    echo "FAIL: zero .rs files found under ${src_dir} (anti-vacuity)" >&2
    return 1
  fi

  awk '
    BEGIN { bad = 0 }
    {
      line = $0
      sub(/\/\/.*/, "", line)
      if (line ~ /(^|[^A-Za-z0-9_])(std[ \t]*::[ \t]*net|tokio[ \t]*::[ \t]*net|reqwest|ureq|hyper|curl)([^A-Za-z0-9_]|$)/) {
        printf "FAIL: BIO-NONET-001 violation in %s:%d: %s\n", FILENAME, FNR, $0 > "/dev/stderr"
        bad++
      }
    }
    END {
      if (bad > 0) exit 1
    }
  ' "${rs_files[@]}"
}

run_checks() {
  local allowlist_path="$1"
  local src_dir="$2"
  local manifest_path="$3"
  local tree_file="$4"
  local tmp_tree=""
  local rc=0

  if [ -n "$tree_file" ]; then
    check_allowlist_and_tree "$allowlist_path" "$tree_file"
  else
    tmp_tree="$(mktemp)"
    if ! cargo tree --manifest-path "$manifest_path" -p aprender-bio -e normal --prefix none --no-dedupe > "$tmp_tree"; then
      rm -f "$tmp_tree"
      echo "FAIL: cargo tree failed for ${manifest_path}" >&2
      return 1
    fi
    check_allowlist_and_tree "$allowlist_path" "$tmp_tree" || rc=$?
    rm -f "$tmp_tree"
    if [ "$rc" -ne 0 ]; then
      return "$rc"
    fi
  fi

  check_no_network_and_safety "$src_dir" "$manifest_path"
}

assert_fails() {
  local label="$1"
  shift
  if "$@" >/dev/null 2>&1; then
    echo "SELF-TEST FAIL (${label}): expected failure but succeeded" >&2
    return 1
  fi
  echo "  self-test PASS (refused): ${label}"
}

assert_passes() {
  local label="$1"
  shift
  if ! "$@" >/dev/null 2>&1; then
    echo "SELF-TEST FAIL (${label}): expected pass but failed" >&2
    return 1
  fi
  echo "  self-test PASS (accepted): ${label}"
}

run_self_test() {
  local tmp_dir
  tmp_dir="$(mktemp -d)"
  # shellcheck disable=SC2064
  trap "rm -rf '${tmp_dir}'" RETURN

  mkdir -p "${tmp_dir}/good/src" "${tmp_dir}/empty_src"
  printf '# allowlist\naprender-bio\n' > "${tmp_dir}/allow_good.txt"
  printf '# comments only\n\n' > "${tmp_dir}/allow_empty.txt"
  printf 'aprender-bio v0.76.1 (/tmp/aprender-bio)\n' > "${tmp_dir}/tree_good.txt"
  printf 'aprender-bio v0.76.1 (/tmp/aprender-bio)\nzstd-sys v2.0.0\n' > "${tmp_dir}/tree_unlisted.txt"
  printf 'other-crate v1.0.0\n' > "${tmp_dir}/tree_no_root.txt"
  : > "${tmp_dir}/tree_empty.txt"

  cat > "${tmp_dir}/good/Cargo.toml" <<'EOF'
[package]
name = "aprender-bio"
version = "0.76.1"

[lints]
workspace = true
EOF
  cat > "${tmp_dir}/good/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
// Comment mentioning std::net is allowed in docs/comments.
pub fn ok() -> u8 { 1 }
EOF

  cp "${tmp_dir}/good/Cargo.toml" "${tmp_dir}/bad_lints.toml"
  printf '[package]\nname = "aprender-bio"\n' > "${tmp_dir}/bad_lints.toml"

  mkdir -p "${tmp_dir}/bad_net/src" "${tmp_dir}/bad_unsafe/src"
  cat > "${tmp_dir}/bad_net/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use std::net::TcpStream;
pub fn bad() { let _ = std::any::type_name::<TcpStream>(); }
EOF
  cat > "${tmp_dir}/bad_unsafe/src/lib.rs" <<'EOF'
pub fn no_forbid() -> u8 { 1 }
EOF

  echo "Running BIO-DEPS-001 / BIO-NONET-001 self-tests..."
  assert_passes "clean allowlist + tree + src + manifest" \
    run_checks "${tmp_dir}/allow_good.txt" "${tmp_dir}/good/src" "${tmp_dir}/good/Cargo.toml" "${tmp_dir}/tree_good.txt"
  assert_fails "unlisted crate in cargo tree" \
    check_allowlist_and_tree "${tmp_dir}/allow_good.txt" "${tmp_dir}/tree_unlisted.txt"
  assert_fails "empty cargo tree (anti-vacuity)" \
    check_allowlist_and_tree "${tmp_dir}/allow_good.txt" "${tmp_dir}/tree_empty.txt"
  assert_fails "missing root aprender-bio in tree" \
    check_allowlist_and_tree "${tmp_dir}/allow_good.txt" "${tmp_dir}/tree_no_root.txt"
  assert_fails "empty allowlist (anti-vacuity)" \
    check_allowlist_and_tree "${tmp_dir}/allow_empty.txt" "${tmp_dir}/tree_good.txt"
  assert_fails "std::net in source (BIO-NONET-001)" \
    check_no_network_and_safety "${tmp_dir}/bad_net/src" "${tmp_dir}/good/Cargo.toml"
  assert_fails "missing #![forbid(unsafe_code)]" \
    check_no_network_and_safety "${tmp_dir}/bad_unsafe/src" "${tmp_dir}/good/Cargo.toml"
  assert_fails "missing [lints] workspace = true" \
    check_no_network_and_safety "${tmp_dir}/good/src" "${tmp_dir}/bad_lints.toml"
  assert_fails "missing lib.rs in empty src dir (anti-vacuity)" \
    check_no_network_and_safety "${tmp_dir}/empty_src" "${tmp_dir}/good/Cargo.toml"
  echo "SELF-TEST PASS: 9/9 checks verified."
}

if [ "$RUN_SELF_TEST" -eq 1 ]; then
  run_self_test
  exit 0
fi

run_checks "$ALLOWLIST" "$SRC_DIR" "$MANIFEST" "$TREE_FILE"
echo "PASS: BIO-DEPS-001 allowlist, zero-unsafe, and BIO-NONET-001 checks succeeded."
