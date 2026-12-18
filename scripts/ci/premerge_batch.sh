#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --self-test | --repo <dir> --base <ref> --cmd <test_cmd> --receipt-dir <dir> <head1> [head2 ...]" >&2
}

json_field() {
  awk -v k="\"$2\":" '
    { i = index($0, k); if (i > 0) { s = substr($0, i + length(k)); gsub(/^[[:space:]]*"/, "", s); sub(/".*$/, "", s); print s; exit } }
  ' "$1"
}

write_receipt() {
  local file="$1" tree="$2" cmd_hash="$3" heads_csv="$4" result="$5" culprit="$6" wall_s="$7"
  local host_name
  host_name=$(hostname 2>/dev/null || echo "unknown")
  mkdir -p "$(dirname "$file")"
  printf '{"tree":"%s","cmd_hash":"%s","heads":"%s","result":"%s","culprit":"%s","wall_s":%s,"host":"%s"}\n' \
    "$tree" "$cmd_hash" "$heads_csv" "$result" "$culprit" "$wall_s" "$host_name" > "$file"
}

merge_and_tree() {
  local repo="$1" base="$2" scratch="$3"
  shift 3
  git clone --quiet --shared "$repo" "$scratch"
  git -C "$scratch" config user.email "ci@local"
  git -C "$scratch" config user.name "CI"
  local base_ref="$base"
  git -C "$scratch" rev-parse --verify --quiet "${base_ref}^{commit}" >/dev/null || base_ref="origin/$base"
  git -C "$scratch" rev-parse --verify --quiet "${base_ref}^{commit}" >/dev/null || { echo "INVALID_BASE $base" >&2; return 2; }
  git -C "$scratch" checkout --quiet "$base_ref" || return 2
  local h ref
  for h in "$@"; do
    ref="$h"
    if ! git -C "$scratch" rev-parse --verify --quiet "$ref" >/dev/null; then
      ref="origin/$h"
    fi
    if ! git -C "$scratch" merge --no-edit --quiet "$ref"; then
      echo "MERGE_CONFLICT $h" >&2
      return 2
    fi
  done
  git -C "$scratch" rev-parse 'HEAD^{tree}'
}

try_half() {
  local repo="$1" base="$2" cmd="$3"
  shift 3
  local scratch; scratch=$(mktemp -d)
  if merge_and_tree "$repo" "$base" "$scratch" "$@" >/dev/null; then
    if ! (cd "$scratch" && bash -c "$cmd") >/dev/null 2>&1; then
      rm -rf "${scratch:?}"
      return 0
    fi
  fi
  rm -rf "${scratch:?}"
  return 1
}

find_culprit() {
  local repo="$1" base="$2" cmd="$3"
  shift 3
  local -a heads=("$@")
  local count=${#heads[@]}
  if (( count == 1 )); then
    echo "${heads[0]}"
    return 0
  fi
  local mid=$(( count / 2 ))
  local -a left=("${heads[@]:0:mid}")
  local -a right=("${heads[@]:mid}")
  if try_half "$repo" "$base" "$cmd" "${left[@]}"; then
    find_culprit "$repo" "$base" "$cmd" "${left[@]}"
    return 0
  fi
  if try_half "$repo" "$base" "$cmd" "${right[@]}"; then
    find_culprit "$repo" "$base" "$cmd" "${right[@]}"
    return 0
  fi
  echo "none"
}

run_batch() {
  local repo="$1" base="$2" cmd="$3" receipt_dir="$4"
  shift 4
  local -a heads=("$@")
  if (( ${#heads[@]} == 0 )); then
    echo "ERROR: 0 heads provided" >&2
    return 2
  fi
  local scratch; scratch=$(mktemp -d)
  trap 'rm -rf "${scratch:-}"' RETURN
  local tree_sha; tree_sha=$(merge_and_tree "$repo" "$base" "$scratch" "${heads[@]}") || return $?
  local cmd_hash; cmd_hash=$(printf '%s' "$cmd" | sha256sum | awk '{print $1}')
  local receipt="$receipt_dir/$tree_sha-$cmd_hash.json"
  if [[ -f "$receipt" ]]; then
    local r_tree r_cmd r_res
    r_tree=$(json_field "$receipt" "tree")
    r_cmd=$(json_field "$receipt" "cmd_hash")
    r_res=$(json_field "$receipt" "result")
    if [[ "$r_tree" != "$tree_sha" || "$r_cmd" != "$cmd_hash" ]]; then
      echo "ERROR: receipt mismatch (tree=$r_tree cmd=$r_cmd)" >&2
      return 2
    fi
    if [[ "$r_res" == "PASS" ]]; then
      echo "REUSE $tree_sha"
      return 0
    fi
  fi
  local heads_csv; heads_csv=$(IFS=,; echo "${heads[*]}")
  local t0=$SECONDS rc=0
  (cd "$scratch" && bash -c "$cmd") || rc=$?
  local wall_s=$(( SECONDS - t0 ))
  if (( rc == 0 )); then
    write_receipt "$receipt" "$tree_sha" "$cmd_hash" "$heads_csv" "PASS" "none" "$wall_s"
    echo "PASS $tree_sha"
    return 0
  fi
  local culprit="none"
  if (( ${#heads[@]} == 1 )); then
    culprit="${heads[0]}"
  else
    culprit=$(find_culprit "$repo" "$base" "$cmd" "${heads[@]}")
  fi
  write_receipt "$receipt" "$tree_sha" "$cmd_hash" "$heads_csv" "FAIL" "$culprit" "$wall_s"
  echo "FAIL $tree_sha culprit=$culprit"
  return 1
}

run_self_test() {
  local tmp; tmp=$(mktemp -d)
  trap 'rm -rf "${tmp:-}"' RETURN
  local repo="$tmp/repo" rdir="$tmp/receipts" marker="$tmp/ran"
  git init --quiet "$repo"
  git -C "$repo" config user.email "test@local"
  git -C "$repo" config user.name "Test"
  echo "ok" > "$repo/base.txt"
  git -C "$repo" add base.txt
  git -C "$repo" commit --quiet -m "base"
  git -C "$repo" branch -M main
  local b
  for b in g1 bad g2; do
    git -C "$repo" checkout --quiet -b "$b" main
    echo "$b" > "$repo/$b.txt"
    git -C "$repo" add "$b.txt"
    git -C "$repo" commit --quiet -m "$b"
  done

  local cmd="touch '$marker'; test ! -f bad.txt" rc=0
  run_batch "$repo" main "$cmd" "$rdir" g1 bad g2 >/dev/null || rc=$?
  (( rc == 1 )) || { echo "FAIL (a): rc=$rc" >&2; return 1; }
  local rfile; rfile=$(find "$rdir" -name '*.json' | head -n1)
  [[ "$(json_field "$rfile" "culprit")" == "bad" ]] || { echo "FAIL (a): culprit" >&2; return 1; }

  rm -rf "${rdir:?}" "${marker:?}"
  run_batch "$repo" main "$cmd" "$rdir" g1 g2 >/dev/null
  [[ -f "$marker" ]] || { echo "FAIL (b): cmd did not run" >&2; return 1; }

  rm -f "${marker:?}"
  local out; out=$(run_batch "$repo" main "$cmd" "$rdir" g1 g2)
  [[ "$out" == REUSE* && ! -f "$marker" ]] || { echo "FAIL (c): $out" >&2; return 1; }

  rfile=$(find "$rdir" -name '*.json' | head -n1)
  sed -i 's/"tree":"[^"]*"/"tree":"0000000000000000000000000000000000000000"/' "$rfile"
  rc=0; run_batch "$repo" main "$cmd" "$rdir" g1 g2 >/dev/null 2>&1 || rc=$?
  (( rc == 2 )) || { echo "FAIL (d): rc=$rc" >&2; return 1; }
  rc=0; run_batch "$repo" main "$cmd" "$rdir" >/dev/null 2>&1 || rc=$?
  (( rc == 2 )) || { echo "FAIL (e): rc=$rc" >&2; return 1; }

  rm -rf "${rdir:?}"
  run_batch "$repo" main "true" "$rdir" g1 g2 >/dev/null
  rc=0; out=$(run_batch "$repo" main "false" "$rdir" g1 g2) || rc=$?
  (( rc == 1 )) && [[ "$out" != REUSE* ]] || { echo "FAIL (f): rc=$rc out=$out" >&2; return 1; }
  rm -rf "${rdir:?}"
  rc=0; run_batch "$repo" no-such-ref-xyz "true" "$rdir" g1 g2 >/dev/null 2>&1 || rc=$?
  (( rc == 2 )) && [[ -z "$(find "$rdir" -name '*.json' 2>/dev/null)" ]] || { echo "FAIL (g): rc=$rc" >&2; return 1; }
  echo "SELF-TEST PASS"
}

main() {
  [[ "${1:-}" == "--self-test" ]] && { run_self_test; return 0; }
  local repo="" base="" cmd="" receipt_dir=""
  while (( $# > 0 )); do
    case "$1" in
      --repo) repo="$2"; shift 2 ;;
      --base) base="$2"; shift 2 ;;
      --cmd) cmd="$2"; shift 2 ;;
      --receipt-dir) receipt_dir="$2"; shift 2 ;;
      --help|-h) usage; return 0 ;;
      --) shift; break ;;
      -*) echo "Unknown option: $1" >&2; usage; return 2 ;;
      *) break ;;
    esac
  done
  [[ -n "$repo" && -n "$base" && -n "$cmd" && -n "$receipt_dir" ]] || { usage; return 2; }
  run_batch "$repo" "$base" "$cmd" "$receipt_dir" "$@"
}

main "$@"
