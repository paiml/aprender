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

# check_allowlist_and_tree ALLOWLIST TREE
# Every crate in the `cargo tree` closure must appear in the allowlist.
check_allowlist_and_tree() {
  local allowlist_path="$1"
  local tree_path="$2"
  local allow_count=0

  if [ ! -f "$allowlist_path" ]; then
    echo "FAIL: allowlist not found: ${allowlist_path}" >&2
    return 1
  fi
  if [ ! -f "$tree_path" ]; then
    echo "FAIL: cargo tree input not found: ${tree_path}" >&2
    return 1
  fi

  # Anti-vacuity, checked BEFORE the tree scan: an empty allowlist would
  # otherwise refuse every crate and say nothing useful about the tree.
  allow_count="$(awk '
    { sub(/#.*/, ""); gsub(/^[ \t]+|[ \t]+$/, "") }
    $0 != "" { n++ }
    END { print n + 0 }
  ' "$allowlist_path")"
  if [ "$allow_count" -eq 0 ]; then
    echo "FAIL: allowlist is empty (anti-vacuity): ${allowlist_path}" >&2
    return 1
  fi

  awk '
    BEGIN { tree_count = 0; saw_root = 0; bad = 0 }
    FNR == NR {
      line = $0
      sub(/#.*/, "", line)
      gsub(/^[ \t]+|[ \t]+$/, "", line)
      if (line != "") allowed[line] = 1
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
      if (tree_count == 0) {
        print "FAIL: cargo tree produced zero crates (anti-vacuity)" > "/dev/stderr"
        exit 1
      }
      if (saw_root == 0) {
        print "FAIL: cargo tree output did not include root crate aprender-bio" > "/dev/stderr"
        exit 1
      }
      if (bad > 0) exit 1
    }
  ' "$allowlist_path" "$tree_path"
}

# strip_rust_source FILE
# Writes FILE to stdout with comments and string/char literal contents removed.
# One output line per input line, so line numbers survive. State persists across
# lines, so block comments, nested /* */, normal strings with \" and \\ escapes,
# and raw strings r#"..."# are handled. A string keeps its quotes as "" so code
# after it stays visible. Awk program is single-quoted: no literal quote
# characters inside it, octal \047 stands for a single quote.
strip_rust_source() {
  awk '
    function isid(ch) { return ch ~ /^[A-Za-z0-9_]$/ }
    # raw_at: if a raw string opens at position i, return 1 + its hash count, else 0.
    function raw_at(line, i,   p, q, j, h) {
      p = (i > 1) ? substr(line, i - 1, 1) : ""
      q = (i > 2) ? substr(line, i - 2, 1) : ""
      if (isid(p) && !(p == "b" && !isid(q))) return 0
      j = i + 1
      h = 0
      while (substr(line, j, 1) == "#") { h++; j++ }
      if (substr(line, j, 1) == "\"") return h + 1
      return 0
    }
    function hashes_follow(line, k, h,   m) {
      for (m = 0; m < h; m++) if (substr(line, k + m, 1) != "#") return 0
      return 1
    }
    BEGIN { st = 0; depth = 0; rawh = 0; q = "\047"; dq = "\042"; bs = "\134" }
    # st: 0 code, 1 block comment, 2 string, 3 raw string
    {
      line = $0
      len = length(line)
      out = ""
      i = 1
      while (i <= len) {
        c = substr(line, i, 1)
        n = substr(line, i + 1, 1)
        if (st == 1) {
          if (c == "/" && n == "*") { depth++; i += 2; continue }
          if (c == "*" && n == "/") { depth--; i += 2; if (depth == 0) st = 0; continue }
          i++; continue
        }
        if (st == 2) {
          if (c == bs) { i += 2; continue }
          if (c == dq) { out = out dq; st = 0 }
          i++; continue
        }
        if (st == 3) {
          if (c == dq && hashes_follow(line, i + 1, rawh)) { out = out dq; st = 0; i += rawh + 1; continue }
          i++; continue
        }
        if (c == "/" && n == "/") break
        if (c == "/" && n == "*") { st = 1; depth = 1; i += 2; continue }
        if (c == dq) { out = out dq; st = 2; i++; continue }
        if (c == "r") {
          h = raw_at(line, i)
          if (h > 0) { out = out dq; st = 3; rawh = h - 1; i += h + 1; continue }
        }
        if (c == q) {
          if (n == bs) {
            j = i + 3
            while (j <= len && substr(line, j, 1) != q) j++
            if (j <= len) { out = out q q; i = j + 1; continue }
          } else if (substr(line, i + 2, 1) == q) {
            out = out q q; i += 3; continue
          }
          out = out c; i++; continue
        }
        out = out c
        i++
      }
      print out
    }
  ' "$1"
}

# scan_rust_file FILE
# Fails (exit 1) on a BIO-NONET-001 networking path, a networking crate use, or an
# `unsafe` token, after comment and string stripping. Statements are buffered
# across lines up to `;`, so a multi-line `use std::{ ... net::X };` is caught.
scan_rust_file() {
  local file="$1"
  strip_rust_source "$file" | awk -v file="$file" '
    function check_grouped_use(s,   rest, open_idx, close_idx, body, depth, k, ch) {
      rest = s
      while (match(rest, /(^|[^A-Za-z0-9_])use[ \t]+(::[ \t]*)?(std|core|tokio)[ \t]*::([ \t]*(os|unix)[ \t]*::)*[ \t]*\{/)) {
        open_idx = RSTART + RLENGTH - 1
        depth = 0
        close_idx = 0
        for (k = open_idx; k <= length(rest); k++) {
          ch = substr(rest, k, 1)
          if (ch == "{") depth++
          else if (ch == "}") {
            depth--
            if (depth == 0) { close_idx = k; break }
          }
        }
        if (close_idx > open_idx) {
          body = substr(rest, open_idx + 1, close_idx - open_idx - 1)
          rest = substr(rest, close_idx + 1)
        } else {
          body = substr(rest, open_idx + 1)
          rest = ""
        }
        if (body ~ /(^|[^A-Za-z0-9_])net([^A-Za-z0-9_]|$)/) return 1
      }
      return 0
    }
    function check_stmt(s, at) {
      if (s ~ /(^|[^A-Za-z0-9_])(std|core|tokio)[ \t]*::[ \t]*net([^A-Za-z0-9_]|$)/ ||
          s ~ /(^|[^A-Za-z0-9_])(std|core)[ \t]*::[ \t]*os[ \t]*::[ \t]*unix[ \t]*::[ \t]*net([^A-Za-z0-9_]|$)/ ||
          check_grouped_use(s) ||
          s ~ /(^|[^A-Za-z0-9_])(reqwest|ureq|hyper|curl|surf|isahc)[ \t]*::/ ||
          s ~ /(^|[^A-Za-z0-9_])use[ \t]+(::)?(reqwest|ureq|hyper|curl|surf|isahc)([^A-Za-z0-9_]|$)/ ||
          s ~ /(^|[^A-Za-z0-9_])extern[ \t]+crate[ \t]+(reqwest|ureq|hyper|curl|surf|isahc)([^A-Za-z0-9_]|$)/) {
        printf "FAIL: BIO-NONET-001 violation in %s:%d: %.160s\n", file, at, s > "/dev/stderr"
        bad++
      }
    }
    BEGIN { bad = 0; stmt = ""; start = 1 }
    {
      if (stmt ~ /^[ \t]*$/) start = FNR
      if ($0 ~ /(^|[^A-Za-z0-9_])unsafe([^A-Za-z0-9_]|$)/) {
        printf "FAIL: unsafe keyword in %s:%d (zero-unsafe policy): %s\n", file, FNR, $0 > "/dev/stderr"
        bad++
      }
      stmt = stmt " " $0
      if (index($0, ";") > 0) { check_stmt(stmt, start); stmt = "" }
    }
    END {
      if (stmt !~ /^[ \t]*$/) check_stmt(stmt, start)
      if (bad > 0) exit 1
    }
  '
}

check_no_network_and_safety() {
  local src_dir="$1"
  local manifest_path="$2"
  local rs_files=()
  local lib_rs="${src_dir}/lib.rs"
  local f
  local bad=0

  if [ ! -d "$src_dir" ]; then
    echo "FAIL: source directory not found: ${src_dir}" >&2
    return 1
  fi
  if [ ! -f "$manifest_path" ]; then
    echo "FAIL: manifest not found: ${manifest_path}" >&2
    return 1
  fi

  # Anti-vacuity first: an empty src/ must hit this message, not lib.rs's.
  while IFS= read -r f; do
    rs_files+=("$f")
  done < <(find "$src_dir" -type f -name '*.rs' | LC_ALL=C sort)

  if [ "${#rs_files[@]}" -eq 0 ]; then
    echo "FAIL: zero .rs files found under ${src_dir} (anti-vacuity)" >&2
    return 1
  fi

  if [ ! -f "$lib_rs" ]; then
    echo "FAIL: lib.rs not found: ${lib_rs}" >&2
    return 1
  fi

  # Checked on the comment- and string-stripped lib.rs, so a commented-out
  # or quoted attribute does not count. Accepts multi-lint forms like
  # #![forbid(unsafe_code, missing_docs)].
  if ! strip_rust_source "$lib_rs" | awk '
    /^[ \t]*#!\[forbid\(([^)]*[^A-Za-z0-9_])?unsafe_code([^A-Za-z0-9_][^)]*)?\)\]/ { found = 1 }
    END { exit(found ? 0 : 1) }
  '; then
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

  local build_rs
  build_rs="$(dirname "$manifest_path")/build.rs"
  if [ -f "$build_rs" ]; then
    rs_files+=("$build_rs")
  fi

  for f in "${rs_files[@]}"; do
    scan_rust_file "$f" || bad=1
  done
  [ "$bad" -eq 0 ]
}

# run_checks ALLOWLIST SRC_DIR MANIFEST TREE_FILE
# Both checks always run. The result is non-zero if EITHER fails, and this holds
# inside `if` or `||` contexts, where set -e is off.
run_checks() {
  local allowlist_path="$1"
  local src_dir="$2"
  local manifest_path="$3"
  local tree_file="$4"
  local tmp_tree=""
  local tree_rc=0
  local src_rc=0

  if [ -n "$tree_file" ]; then
    check_allowlist_and_tree "$allowlist_path" "$tree_file" || tree_rc=$?
  else
    tmp_tree="$(mktemp)"
    if ! cargo tree --manifest-path "$manifest_path" -p aprender-bio --locked --offline --all-features --target all -e normal,build --prefix none --no-dedupe > "$tmp_tree"; then
      rm -f "$tmp_tree"
      echo "FAIL: cargo tree failed for ${manifest_path}" >&2
      return 1
    fi
    check_allowlist_and_tree "$allowlist_path" "$tmp_tree" || tree_rc=$?
    rm -f "$tmp_tree"
  fi

  check_no_network_and_safety "$src_dir" "$manifest_path" || src_rc=$?

  if [ "$tree_rc" -ne 0 ]; then
    return "$tree_rc"
  fi
  return "$src_rc"
}

ST_TOTAL=0
ST_PASS=0

# assert_fails LABEL EXPECTED_REGEX CMD...
# Passes only if CMD exits non-zero AND its stderr matches EXPECTED_REGEX,
# so every refusal is proven to be the intended one.
assert_fails() {
  local label="$1"
  local expected="$2"
  local errf
  local rc=0
  shift 2
  ST_TOTAL=$((ST_TOTAL + 1))
  errf="$(mktemp)"
  "$@" >/dev/null 2>"$errf" || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "SELF-TEST FAIL (${label}): expected failure but succeeded" >&2
    rm -f "$errf"
    return 1
  fi
  if ! grep -Eq -- "$expected" "$errf"; then
    echo "SELF-TEST FAIL (${label}): failed for the wrong reason; wanted /${expected}/, got:" >&2
    cat "$errf" >&2
    rm -f "$errf"
    return 1
  fi
  rm -f "$errf"
  ST_PASS=$((ST_PASS + 1))
  echo "  self-test PASS (refused: ${expected}): ${label}"
}

assert_passes() {
  local label="$1"
  shift
  ST_TOTAL=$((ST_TOTAL + 1))
  if ! "$@" >/dev/null 2>&1; then
    echo "SELF-TEST FAIL (${label}): expected pass but failed" >&2
    return 1
  fi
  ST_PASS=$((ST_PASS + 1))
  echo "  self-test PASS (accepted): ${label}"
}

# new_case NAME: a clean crate skeleton under the temp dir; prints its path.
new_case() {
  local d="${ST_TMP}/cases/$1"
  mkdir -p "$d/src"
  printf '#![forbid(unsafe_code)]\npub fn ok() -> u8 { 1 }\n' > "$d/src/lib.rs"
  printf '[package]\nname = "aprender-bio"\nversion = "0.76.1"\n\n[lints]\nworkspace = true\n' > "$d/Cargo.toml"
  printf '%s' "$d"
}

run_self_test() {
  local tmp_dir
  local d
  local crate
  tmp_dir="$(mktemp -d)"
  ST_TMP="$tmp_dir"
  # shellcheck disable=SC2064
  trap "rm -rf '${tmp_dir}'" RETURN

  mkdir -p "${tmp_dir}/good/src" "${tmp_dir}/empty_src" "${tmp_dir}/cases"
  printf '# allowlist\naprender-bio\n' > "${tmp_dir}/allow_good.txt"
  printf '# allowlist with another crate\naprender-bio\nother-crate\n' > "${tmp_dir}/allow_other.txt"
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
  mkdir -p "${tmp_dir}/no_lib/src"
  printf 'pub fn other() -> u8 { 2 }\n' > "${tmp_dir}/no_lib/src/other.rs"

  echo "Running BIO-DEPS-001 / BIO-NONET-001 self-tests..."

  # --- Allowlist and cargo-tree checks ---
  assert_passes "clean allowlist + tree + src + manifest" \
    run_checks "${tmp_dir}/allow_good.txt" "${tmp_dir}/good/src" "${tmp_dir}/good/Cargo.toml" "${tmp_dir}/tree_good.txt"
  assert_fails "--tree-file: allowlist-only failure, source clean, run_checks non-zero" "unlisted dependency.*zstd-sys" \
    run_checks "${tmp_dir}/allow_good.txt" "${tmp_dir}/good/src" "${tmp_dir}/good/Cargo.toml" "${tmp_dir}/tree_unlisted.txt"
  assert_fails "source-only failure, tree clean, run_checks non-zero" "BIO-NONET-001 violation" \
    run_checks "${tmp_dir}/allow_good.txt" "${tmp_dir}/bad_net/src" "${tmp_dir}/good/Cargo.toml" "${tmp_dir}/tree_good.txt"
  assert_fails "unlisted crate in cargo tree" "unlisted dependency.*zstd-sys" \
    check_allowlist_and_tree "${tmp_dir}/allow_good.txt" "${tmp_dir}/tree_unlisted.txt"
  assert_fails "empty cargo tree (anti-vacuity)" "zero crates" \
    check_allowlist_and_tree "${tmp_dir}/allow_good.txt" "${tmp_dir}/tree_empty.txt"
  assert_fails "missing root aprender-bio in tree (bad==0)" "root.*aprender-bio" \
    check_allowlist_and_tree "${tmp_dir}/allow_other.txt" "${tmp_dir}/tree_no_root.txt"
  assert_fails "empty allowlist refused before tree scan" "allowlist.*empty" \
    check_allowlist_and_tree "${tmp_dir}/allow_empty.txt" "${tmp_dir}/tree_good.txt"

  # --- Manifest and src-tree structure ---
  assert_fails "missing [lints] workspace = true" "missing \\[lints\\] workspace" \
    check_no_network_and_safety "${tmp_dir}/good/src" "${tmp_dir}/bad_lints.toml"
  assert_fails "missing #![forbid(unsafe_code)]" "missing #!\\[forbid" \
    check_no_network_and_safety "${tmp_dir}/bad_unsafe/src" "${tmp_dir}/good/Cargo.toml"
  assert_fails "empty src dir: zero .rs files (anti-vacuity)" "zero \\.rs files" \
    check_no_network_and_safety "${tmp_dir}/empty_src" "${tmp_dir}/good/Cargo.toml"
  assert_fails "missing lib.rs while another .rs exists" "lib\\.rs not found" \
    check_no_network_and_safety "${tmp_dir}/no_lib/src" "${tmp_dir}/good/Cargo.toml"
  assert_fails "std::net in source (BIO-NONET-001)" "BIO-NONET-001 violation" \
    check_no_network_and_safety "${tmp_dir}/bad_net/src" "${tmp_dir}/good/Cargo.toml"

  # --- Positive: prose and quoted tokens must not trigger ---
  d="$(new_case prose_string)"
  cat > "$d/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
pub fn s() -> &'static str { "hyper-variable curl reqwest unsafe" }
// std::net in a line comment
pub fn raw() -> &'static str { r#"reqwest::get and std::net::TcpStream"# }
pub fn q() -> char { '"' }
EOF
  assert_passes "\"hyper-variable\" in string, // std::net in comment, raw string, '\"' char literal" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case block_comment)"
  cat > "$d/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
/* outer /* nested std::net::TcpStream */ still a comment: reqwest::get */
pub fn ok() -> u8 { 1 }
EOF
  assert_passes "nested block comment hides std::net and reqwest" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  # --- Negative: BIO-NONET-001 evasions, one per case ---
  d="$(new_case string_hides_comment)"
  printf 'pub fn f() { let s = "//"; let _ = std::net::TcpStream::connect("127.0.0.1:80"); }\n' >> "$d/src/lib.rs"
  assert_fails "let s = \"//\"; std::net::TcpStream::connect(...)" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case escaped_quote)"
  printf 'pub fn f() { let s = "a\\"//"; let _ = std::net::TcpStream::connect("x"); }\n' >> "$d/src/lib.rs"
  assert_fails "escaped quote does not end the string early" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case grouped_std)"
  printf 'use std::{io, net::TcpStream};\n' >> "$d/src/lib.rs"
  assert_fails "use std::{io, net::TcpStream};" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case unix_net)"
  printf 'use std::os::unix::net::UnixStream;\n' >> "$d/src/lib.rs"
  assert_fails "use std::os::unix::net::UnixStream;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case grouped_core)"
  printf 'use core::{fmt, net::Ipv4Addr};\n' >> "$d/src/lib.rs"
  assert_fails "use core::{fmt, net::Ipv4Addr};" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case grouped_unix)"
  printf 'use std::os::unix::{net::UnixStream};\n' >> "$d/src/lib.rs"
  assert_fails "use std::os::unix::{net::UnixStream};" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case grouped_multiline)"
  printf 'use std::{\n    io,\n    net::TcpStream,\n};\n' >> "$d/src/lib.rs"
  assert_fails "multi-line use std::{ ... net::TcpStream };" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case grouped_std_os_unix_net)"
  printf 'use std::{os::unix::net::UnixStream};\n' >> "$d/src/lib.rs"
  assert_fails "use std::{os::unix::net::UnixStream};" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case grouped_std_os_braced_unix_net)"
  printf 'use std::os::{unix::net::UnixStream};\n' >> "$d/src/lib.rs"
  assert_fails "use std::os::{unix::net::UnixStream};" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case grouped_leading_colons)"
  printf 'use ::std::{io, net::TcpStream};\n' >> "$d/src/lib.rs"
  assert_fails "use ::std::{io, net::TcpStream};" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case mod_net_then_fmt)"
  printf 'pub mod net { use std::{fmt}; pub fn ok() -> usize { fmt::Alignment::Left as usize } }\n' >> "$d/src/lib.rs"
  assert_passes "mod net followed by use std::{fmt}; is not a false positive" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case multi_lint_forbid)"
  cat > "$d/src/lib.rs" <<'EOF'
#![forbid(unsafe_code, missing_docs)]
pub fn ok() -> u8 { 1 }
EOF
  assert_passes "multi-lint #![forbid(unsafe_code, missing_docs)] passes" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case build_rs_net)"
  printf 'fn main() { let _ = std::net::TcpStream::connect("127.0.0.1:1"); }\n' > "$d/build.rs"
  assert_fails "build.rs with std::net::TcpStream" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case tokio_net)"
  printf 'use tokio::net::TcpListener;\n' >> "$d/src/lib.rs"
  assert_fails "use tokio::net::TcpListener;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case use_ureq)"
  printf 'use ureq;\n' >> "$d/src/lib.rs"
  assert_fails "use ureq;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case use_surf)"
  printf 'use surf;\n' >> "$d/src/lib.rs"
  assert_fails "use surf;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case use_isahc)"
  printf 'use isahc;\n' >> "$d/src/lib.rs"
  assert_fails "use isahc;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  # Nested file under src/sub/ must be scanned.
  for crate in \
    'reqwest::get("http://x");' \
    'ureq::get("http://x");' \
    'hyper::Client::new();' \
    'curl::easy::Easy::new();'
  do
    d="$(new_case "nested_${crate%%::*}")"
    mkdir -p "$d/src/sub"
    printf 'pub fn leak() { %s }\n' "$crate" > "$d/src/sub/net_leak.rs"
    assert_fails "nested src/sub/net_leak.rs: ${crate}" "BIO-NONET-001 violation" \
      check_no_network_and_safety "$d/src" "$d/Cargo.toml"
  done

  d="$(new_case use_hyper)"
  printf 'use hyper::Client;\n' >> "$d/src/lib.rs"
  assert_fails "use hyper::Client;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case use_curl)"
  printf 'use curl::easy::Easy;\n' >> "$d/src/lib.rs"
  assert_fails "use curl::easy::Easy;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case extern_hyper)"
  printf 'extern crate hyper;\n' >> "$d/src/lib.rs"
  assert_fails "extern crate hyper;" "BIO-NONET-001 violation" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  # --- Negative: safety ---
  d="$(new_case commented_forbid)"
  cat > "$d/src/lib.rs" <<'EOF'
/* #![forbid(unsafe_code)] */
pub fn ok() -> u8 { 1 }
EOF
  assert_fails "#![forbid(unsafe_code)] only inside a block comment" "missing #!\\[forbid" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  d="$(new_case unsafe_block)"
  printf 'pub fn u() -> u8 { unsafe { 1 } }\n' >> "$d/src/lib.rs"
  assert_fails "unsafe { } block in a .rs file" "unsafe keyword" \
    check_no_network_and_safety "$d/src" "$d/Cargo.toml"

  if [ "$ST_TOTAL" -eq 0 ] || [ "$ST_PASS" -ne "$ST_TOTAL" ]; then
    echo "SELF-TEST FAIL: ${ST_PASS}/${ST_TOTAL} checks passed." >&2
    return 1
  fi
  echo "SELF-TEST PASS: ${ST_PASS}/${ST_TOTAL} checks verified."
}

if [ "$RUN_SELF_TEST" -eq 1 ]; then
  run_self_test
  exit 0
fi

run_checks "$ALLOWLIST" "$SRC_DIR" "$MANIFEST" "$TREE_FILE"
echo "PASS: BIO-DEPS-001 allowlist, zero-unsafe, and BIO-NONET-001 checks succeeded."
