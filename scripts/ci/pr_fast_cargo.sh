#!/usr/bin/env bash
# ORDER 222 pr-fast, step 2 (inside the sovereign-ci container): build, lint and test the crates the plan named.
#
#   bash scripts/ci/pr_fast_cargo.sh PLANDIR
#
# PLANDIR holds crates.txt and root.txt written by scripts/ci/pr_fast_plan.sh. The workspace is mounted
# read-only at /w; cargo writes only under CARGO_TARGET_DIR. Every cargo command has stdin from /dev/null,
# and the list is read with mapfile, so no build script or test can consume the rest of the list.
set -euo pipefail
plan="${1:?usage: $0 PLANDIR}"
[ -f "$plan/crates.txt" ] && [ -f "$plan/root.txt" ] || { echo "::error::no plan in $plan" >&2; exit 1; }
IFS= read -r root_flag < "$plan/root.txt"
if [ "$root_flag" = 1 ]; then
  echo "workspace-wide change: cargo check --workspace; clippy --workspace --lib"
  cargo check --workspace --locked </dev/null
  cargo clippy --workspace --lib --locked -- -D warnings </dev/null
fi
mapfile -t rows < "$plan/crates.txt"
for row in "${rows[@]}"; do
  [ -n "$row" ] || continue
  read -r c kind <<< "$row"
  case "$kind" in
    lib) tgt=--lib ;;
    bin) tgt=--bins ;;
    *) echo "::error::unknown target kind '$kind' for $c" >&2; exit 1 ;;
  esac
  echo "== $c ($kind): clippy, build, test"
  cargo clippy -p "$c" "$tgt" --locked -- -D warnings </dev/null
  cargo build -p "$c" --locked </dev/null
  cargo test -p "$c" "$tgt" --locked </dev/null
done
echo "pr-fast cargo: ${#rows[@]} crate(s) done; workspace-wide=$root_flag"
