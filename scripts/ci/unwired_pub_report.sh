#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 [--self-test | [--strict] <crate_src_dir>]" >&2
  exit 2
}

scan_dir() {
  local strict="$1"
  local src_dir="$2"
  local file_count total=0 unwired=0
  local decl_file decl_line decl_name wired other decls
  local -a rs_files=()

  if [[ ! -d "$src_dir" ]]; then
    echo "ERROR: directory not found: $src_dir" >&2
    return 2
  fi

  while IFS= read -r -d '' f; do
    rs_files+=("$f")
  done < <(find "$src_dir" -type f -name '*.rs' -print0 | sort -z)

  file_count="${#rs_files[@]}"
  if [[ "$file_count" -eq 0 ]]; then
    echo "ERROR: zero .rs files found under $src_dir" >&2
    return 2
  fi

  decls=$(awk '
    BEGIN { in_test = 0; depth = 0; pending_test = 0 }
    FNR == 1 { in_test = 0; depth = 0; pending_test = 0 }
    /^[[:space:]]*#\[cfg\(test\)\]/ { pending_test = 1; next }
    {
      line = $0
      if (pending_test && !in_test && index(line, "{") > 0) {
        in_test = 1; pending_test = 0; depth = 0
      }
      if (in_test) {
        n_open = gsub(/\{/, "{", line)
        n_close = gsub(/\}/, "}", line)
        depth += n_open - n_close
        if (depth <= 0) { in_test = 0; depth = 0 }
        next
      }
      if ($0 ~ /^[[:space:]]*pub[[:space:]]+(async[[:space:]]+)?(unsafe[[:space:]]+)?fn[[:space:]]+[A-Za-z_][A-Za-z0-9_]*/) {
        tmp = $0
        sub(/^[[:space:]]*pub[[:space:]]+(async[[:space:]]+)?(unsafe[[:space:]]+)?fn[[:space:]]+/, "", tmp)
        sub(/[^A-Za-z0-9_].*$/, "", tmp)
        name = tmp
        if (name != "" && name != "main" && name != "new" && name != "default" && name != "fmt") {
          printf "%s\t%d\t%s\n", FILENAME, FNR, name
        }
      }
    }
  ' "${rs_files[@]}")

  if [[ -n "$decls" ]]; then
    while IFS=$'\t' read -r decl_file decl_line decl_name; do
      [[ -z "$decl_name" ]] && continue
      total=$((total + 1))
      wired=0
      for other in "${rs_files[@]}"; do
        [[ "$other" == "$decl_file" ]] && continue
        if grep -Eq "(^|[^A-Za-z0-9_])${decl_name}([^A-Za-z0-9_]|$)" "$other"; then
          wired=1
          break
        fi
      done
      if [[ "$wired" -eq 0 ]]; then
        echo "UNWIRED ${decl_file}:${decl_line} ${decl_name}"
        unwired=$((unwired + 1))
      fi
    done <<< "$decls"
  fi

  echo "SUMMARY: scanned=${file_count} pub_fns=${total} unwired=${unwired}"
  if [[ "$strict" -eq 1 && "$unwired" -gt 0 ]]; then
    return 1
  fi
  return 0
}

run_self_test() {
  _TMP_DIR=$(mktemp -d)
  local tmp_dir="$_TMP_DIR"
  if [[ -z "$tmp_dir" || "$tmp_dir" == "/" ]]; then
    echo "ERROR: invalid temp dir" >&2
    exit 1
  fi
  trap '[[ -n "${_TMP_DIR:-}" ]] && rm -rf -- "${_TMP_DIR:?}"' EXIT

  # (a) Planted unwired pub fn orphan_helper()
  local dir_a="$tmp_dir/case_a"
  mkdir -p "$dir_a"
  printf 'pub fn orphan_helper() -> i32 {\n    42\n}\n' > "$dir_a/lib.rs"
  local out_a rc_a=0
  out_a=$(scan_dir 0 "$dir_a") || rc_a=$?
  [[ "$rc_a" -eq 0 ]] || { echo "FAIL (a): expected LAB exit 0, got $rc_a" >&2; exit 1; }
  grep -q "UNWIRED .*lib\.rs:1 orphan_helper" <<< "$out_a" || { echo "FAIL (a): missing UNWIRED orphan_helper" >&2; exit 1; }

  local rc_a_strict=0
  scan_dir 1 "$dir_a" >/dev/null || rc_a_strict=$?
  [[ "$rc_a_strict" -eq 1 ]] || { echo "FAIL (a): expected strict exit 1, got $rc_a_strict" >&2; exit 1; }

  # (b) Wired pub fn wired_helper() called from sibling .rs
  local dir_b="$tmp_dir/case_b"
  mkdir -p "$dir_b"
  printf 'pub fn wired_helper() -> i32 { 7 }\npub fn entry() -> i32 { crate::mod_b::caller() }\n' > "$dir_b/mod_a.rs"
  printf 'pub fn caller() -> i32 { crate::mod_a::wired_helper() }\nfn use_entry() -> i32 { crate::mod_a::entry() }\n' > "$dir_b/mod_b.rs"
  local out_b rc_b=0
  out_b=$(scan_dir 1 "$dir_b") || rc_b=$?
  [[ "$rc_b" -eq 0 ]] || { echo "FAIL (b): expected strict exit 0, got $rc_b" >&2; exit 1; }
  grep -q "unwired=0" <<< "$out_b" || { echo "FAIL (b): expected unwired=0, got: $out_b" >&2; exit 1; }

  # (c) Anti-vacuity: empty dir with 0 .rs files exits 2
  local dir_c="$tmp_dir/case_c"
  mkdir -p "$dir_c"
  local rc_c=0
  scan_dir 0 "$dir_c" 2>/dev/null || rc_c=$?
  [[ "$rc_c" -eq 2 ]] || { echo "FAIL (c): expected exit 2 for empty dir, got $rc_c" >&2; exit 1; }

  echo "SELF-TEST PASS: (a) unwired detected (LAB=0, strict=1), (b) wired=0 (strict=0), (c) anti-vacuity=2"
}

main() {
  [[ $# -eq 0 ]] && usage
  if [[ "$1" == "--self-test" ]]; then
    run_self_test
    exit 0
  fi
  local strict=0
  if [[ "$1" == "--strict" ]]; then
    strict=1
    shift
  fi
  [[ $# -eq 1 ]] || usage
  scan_dir "$strict" "$1"
}

main "$@"
