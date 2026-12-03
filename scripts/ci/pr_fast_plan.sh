#!/usr/bin/env bash
# ORDER 222 pr-fast, step 1 (host): the diff -> the crates pr-fast builds, lints and tests.
#
#   scripts/ci/pr_fast_plan.sh BASE HEAD OUTDIR
#
# Writes OUTDIR/crates.txt ("<package> lib|bin" per line, possibly empty) and OUTDIR/root.txt (0|1).
#   crates.txt  each workspace package whose own directory (crates/<name>/) holds a changed path,
#               minus the GPU crates CI's workspace-test excludes (aprender-gpu, aprender-cuda-edge).
#   root.txt    1 when a changed path can change the whole workspace (root Cargo.toml, Cargo.lock,
#               rust-toolchain.toml, .cargo/, or a crate manifest): pr-fast then also runs
#               cargo check --workspace and clippy --workspace --lib.
# Fail closed: a diff, metadata or manifest read that fails exits non-zero. An empty crate list is a
# legitimate answer (a docs-only or CI-only diff has no Rust crate to build) and is reported as such.
set -euo pipefail
[ "$#" -eq 3 ] || { echo "usage: $0 BASE HEAD OUTDIR" >&2; exit 2; }
base="$1" head="$2" out="$3"
mkdir -p "$out"
root="$(git rev-parse --show-toplevel)"
git diff --no-renames --name-only "$base" "$head" > "$out/changed.txt" \
  || { echo "::error::git diff $base $head failed; pr-fast cannot compute its crate set" >&2; exit 1; }
meta="$(cargo metadata --no-deps --format-version 1 --manifest-path "$root/Cargo.toml")" \
  || { echo "::error::cargo metadata failed; pr-fast cannot compute its crate set" >&2; exit 1; }
EXCLUDED=" aprender-gpu aprender-cuda-edge "
printf "" > "$out/crates.txt"
root_flag=0
while IFS= read -r c; do
  [ -n "$c" ] || continue
  case "$c" in
    Cargo.toml | Cargo.lock | rust-toolchain.toml | .cargo/*) root_flag=1 ;;
    crates/*/Cargo.toml) root_flag=1 ;;
  esac
  case "$c" in
    crates/*/*) ;;
    *) continue ;;
  esac
  d="${c#crates/}"; d="${d%%/*}"
  manifest="$root/crates/$d/Cargo.toml"
  [ -f "$manifest" ] || continue # a path under crates/ with no manifest is not a crate (e.g. a removed one)
  # Member check: cargo metadata must list this manifest; a manifest outside the workspace is not built.
  case "$meta" in *"\"manifest_path\":\"$manifest\""*) ;; *) echo "::notice::crates/$d is not a workspace member; not built on PR"; continue ;; esac
  name="$(sed -n 's/^name *= *"\(.*\)"/\1/p' "$manifest" | head -1)"
  [ -n "$name" ] || { echo "::error::no package name in $manifest" >&2; exit 1; }
  case "$EXCLUDED" in *" $name "*) continue ;; esac
  kind=bin
  if grep -q '^\[lib\]' "$manifest" || [ -f "$root/crates/$d/src/lib.rs" ]; then kind=lib; fi
  grep -qx "$name $kind" "$out/crates.txt" || echo "$name $kind" >> "$out/crates.txt"
done < "$out/changed.txt"
sort -u -o "$out/crates.txt" "$out/crates.txt"
echo "$root_flag" > "$out/root.txt"
echo "changed paths: $(grep -c . "$out/changed.txt" || true); crates: $(grep -c . "$out/crates.txt" || true); workspace-wide: $root_flag"
sed 's/^/  /' "$out/crates.txt"
if [ ! -s "$out/crates.txt" ] && [ "$root_flag" = 0 ]; then
  echo "no Rust crate or workspace file changed: nothing to build on this PR"
fi
