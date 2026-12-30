#!/usr/bin/env bash
# ORDER 222 pr-fast, step 1 (host): the diff -> what pr-fast builds, lints and tests.
#
#   scripts/ci/pr_fast_plan.sh BASE HEAD OUTDIR
#
# Writes OUTDIR/mode.txt, OUTDIR/crates.txt, OUTDIR/tests.txt (SOME: the non-gated test targets of direct crates) and
# OUTDIR/benches.txt (SOME: every bench of every planned crate, one "<crate> <bench> [<required-features>]" per line).
#   ALL   the whole workspace (pr_fast_cargo.sh states the commands). Root Cargo.toml, Cargo.lock, toolchain,
#         .cargo/, .github/, ci/, scripts/, a crate manifest, build.rs or non-.rs crate file, a CORE crate, a
#         build-input contract/doc/evidence file, an empty diff, and ANY path that cannot be mapped to a package.
#   SOME  crates.txt holds "<package> direct|dep <lib,bin,test>": the changed packages (direct) and their direct
#         and transitive reverse dependencies (dep), from scripts/affected_set.sh and cargo metadata.
#         Root src/**.rs and tests/**.rs map to the root package `aprender`; a contracts/ change owes
#         aprender-contracts (direct), aprender-contracts-cli and aprender-core; a non-embedded evidence/ change
#         owes all EVIDENCE_READERS from scripts/affected_set.sh (marking aprender-contracts and/or aprender direct
#         when present in EVIDENCE_READERS, preserving ALL-mode root --tests parity).
#   NONE  only docs/, .claude/ or root *.md changed: nothing to compile.
# aprender-gpu and aprender-cuda-edge are dropped, as in CI's workspace-test. A diff whose only changed packages
# are those two is ALL, never an empty pass.
# affected_set.sh's READERS (crates whose tests read other crates' files, most of the workspace) is narrowed to
# aprender-contracts here: the other reader tests run on push to main and nightly (workspace-test).
# Fail closed: a diff or metadata read that fails exits non-zero.
set -euo pipefail
[ "$#" -eq 3 ] || { echo "usage: $0 BASE HEAD OUTDIR" >&2; exit 2; }
base="$1" head="$2" out="$3"
here="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
root="${AFFECTED_ROOT:-$(git rev-parse --show-toplevel)}"
# Three dots: what the PR changed since its merge base. --no-renames: a moved file is its old AND its new path.
git -c core.quotepath=off diff --no-renames --name-only "$base...$head" > "$out/changed.txt" \
  || { echo "::error::git diff $base...$head failed; pr-fast cannot compute its crate set" >&2; exit 1; }
: > "$out/crates.txt"
# SOME only: "<crate> <test target>" for each direct crate's test target WITHOUT required-features (a target with
# features that are off makes `cargo test --test <name>` fail). Made here because the sovereign-ci image has no jq.
: > "$out/tests.txt"
# Present only when SOME may type-check benches by name; without it pr_fast_cargo.sh checks --all-targets.
rm -f -- "$out/benches.txt"
finish() { # mode reason
  echo "$1" > "$out/mode.txt"
  [ "$1" = SOME ] || : > "$out/crates.txt"
  echo "changed paths: $(awk 'END { print NR }' "$out/changed.txt"); pr-fast plan: $1 ($2)"
  sed 's/^/  /' "$out/crates.txt"
  exit 0
}
[ -s "$out/changed.txt" ] || finish ALL "empty diff: nothing was measured"
if [ -n "${AFFECTED_META:-}" ]; then
  meta_file="$AFFECTED_META"
else
  meta_file="$out/metadata.json"
  cargo metadata --no-deps --format-version 1 --manifest-path "$root/Cargo.toml" > "$meta_file" \
    || { echo "::error::cargo metadata failed; pr-fast cannot compute its crate set" >&2; exit 1; }
fi

: > "$out/rest.txt"
: > "$out/direct.txt"
: > "$out/extra.txt"
docs_only=1 root_src=0 contracts=0 evidence=0
while IFS= read -r f; do
  case "$f" in
    docs/* | .claude/*) echo "$f" >> "$out/rest.txt"; continue ;;
  esac
  case "$f" in
    */*) docs_only=0 ;;
    *.md) echo "$f" >> "$out/rest.txt"; continue ;;
    *) docs_only=0 ;;
  esac
  case "$f" in
    src/*.rs) root_src=1; echo aprender >> "$out/direct.txt" ;;
    tests/*.rs) echo aprender >> "$out/direct.txt" ;;
    contracts/*) contracts=1; echo "$f" >> "$out/rest.txt" ;;
    evidence/*) evidence=1; echo "$f" >> "$out/rest.txt" ;;
    *) echo "$f" >> "$out/rest.txt" ;;
  esac
done < "$out/changed.txt"

: > "$out/affected.txt"
if [ -s "$out/rest.txt" ]; then
  AFFECTED_META="$meta_file" AFFECTED_ROOT="$root" AFFECTED_READERS=aprender-contracts \
    bash "$here/affected_set.sh" --diff-from "$out/rest.txt" > "$out/affected.txt" \
    || { echo "::error::affected_set.sh failed" >&2; exit 1; }
  [ -s "$out/affected.txt" ] || { echo "::error::affected_set.sh printed nothing" >&2; exit 1; }
  if grep -qx ALL "$out/affected.txt"; then finish ALL "affected_set.sh: a workspace-wide or unmapped path"; fi
fi
[ "$docs_only" = 0 ] || finish NONE "only docs, agent memory or root markdown changed"

dirs="$(jq -r --arg root "$root/" '.packages[] | [.name, (.manifest_path | ltrimstr($root) | rtrimstr("Cargo.toml") | rtrimstr("/"))] | @tsv' "$meta_file")"
while IFS= read -r f; do
  case "$f" in
    crates/*.rs) awk -F'\t' -v f="$f" '$2 != "" && index(f, $2 "/") == 1 && length($2) > best { best = length($2); n = $1 } END { if (n != "") print n }' <<< "$dirs" >> "$out/direct.txt" ;;
  esac
done < "$out/rest.txt"
if [ "$contracts" = 1 ]; then
  echo aprender-contracts >> "$out/direct.txt"
  printf '%s\n' aprender-contracts-cli aprender-core >> "$out/extra.txt"
fi
if [ "$evidence" = 1 ]; then
  if [ -n "${AFFECTED_EVIDENCE_READERS+x}" ]; then
    ev_raw="$AFFECTED_EVIDENCE_READERS"
  else
    ev_raw="$(sed -n 's/^EVIDENCE_READERS="${AFFECTED_EVIDENCE_READERS:-\(.*\)}"$/\1/p' "$here/affected_set.sh")" \
      || finish ALL "cannot read EVIDENCE_READERS from affected_set.sh: fail closed"
  fi
  ev_lines="$(tr '[:space:]' '\n' <<< "$ev_raw")" || finish ALL "cannot split EVIDENCE_READERS: fail closed"
  ev_rc=0
  ev_nonempty="$(grep -v '^$' <<< "$ev_lines")" || ev_rc=$?
  [ "$ev_rc" -le 1 ] || finish ALL "grep failed parsing EVIDENCE_READERS: fail closed"
  [ -n "$ev_nonempty" ] || finish ALL "EVIDENCE_READERS is empty: fail closed"
  ev_list="$(sort -u <<< "$ev_nonempty")" || finish ALL "sort failed deduplicating EVIDENCE_READERS: fail closed"
  [ -n "$ev_list" ] || finish ALL "EVIDENCE_READERS is empty: fail closed"
  ev_json="$(jq -Rs 'split("\n") | map(select(. != ""))' <<< "$ev_list")" \
    || finish ALL "cannot serialize EVIDENCE_READERS for metadata validation"
  ev_ok="$(jq -r --argjson ev "$ev_json" '
    (.packages | map(.name)) as $m
    | if (($ev | length) > 0) and ((($ev - $m) | length) == 0) then "OK" else "BAD" end' "$meta_file")" \
    || finish ALL "cannot validate EVIDENCE_READERS against cargo metadata"
  [ "$ev_ok" = OK ] || finish ALL "EVIDENCE_READERS contains a non-workspace crate: fail closed"
  ev_buildable="$(sed '/^aprender-gpu$/d; /^aprender-cuda-edge$/d' <<< "$ev_list")" \
    || finish ALL "cannot filter GPU exclusions from EVIDENCE_READERS: fail closed"
  [ -n "$ev_buildable" ] || finish ALL "EVIDENCE_READERS has no buildable crate after GPU exclusions: fail closed"
  while IFS= read -r er; do
    grep -qx -- "$er" "$out/affected.txt" || finish ALL "evidence reader $er missing from affected_set output: fail closed"
  done <<< "$ev_buildable"
  if grep -qx -- aprender-contracts <<< "$ev_buildable"; then
    echo aprender-contracts >> "$out/direct.txt"
  fi
  if grep -qx -- aprender <<< "$ev_buildable"; then
    echo aprender >> "$out/direct.txt"
  fi
fi
if [ "$root_src" = 1 ]; then
  jq -r '(.packages | map({name, deps: [.dependencies[].name]})) as $p
    | def grow($s): ($s + [$p[] | select(any(.deps[]; . as $d | $s | index($d))) | .name] | unique);
      ["aprender"] | until(grow(.) == .; grow(.)) | .[]' "$meta_file" >> "$out/extra.txt"
fi

sort -u "$out/direct.txt" | sed '/^aprender-gpu$/d; /^aprender-cuda-edge$/d' > "$out/direct.sorted"
[ -s "$out/direct.sorted" ] || finish ALL "no changed package that pr-fast may build: never an empty pass"
cat "$out/direct.sorted" "$out/affected.txt" "$out/extra.txt" | sort -u | sed '/^$/d; /^aprender-gpu$/d; /^aprender-cuda-edge$/d' > "$out/names.txt"
while IFS= read -r c; do
  role=dep
  if grep -qx -- "$c" "$out/direct.sorted"; then role=direct; fi
  kinds="$(jq -r --arg n "$c" '.packages[] | select(.name == $n) | [.targets[].kind[]
      | if . == "lib" or . == "rlib" or . == "proc-macro" or . == "cdylib" or . == "staticlib" or . == "dylib" then "lib"
        elif . == "bin" or . == "test" then . else empty end] | unique | join(",")' "$meta_file")"
  [ -n "$kinds" ] || { echo "::error::no lib, bin or test target known for package $c" >&2; exit 1; }
  echo "$c $role $kinds" >> "$out/crates.txt"
  if [ "$role" = direct ] && case ",$kinds," in *,test,*) true ;; *) false ;; esac; then
    tl="$(jq -r --arg n "$c" '.packages[] | select(.name == $n) | .targets[] | select(.kind == ["test"])
      | select((.["required-features"] // []) | length == 0) | .name' "$meta_file")" \
      || { echo "::error::cannot list the test targets of $c; pr-fast cannot plan them" >&2; exit 1; }
    while IFS= read -r tn; do
      if [ -n "$tn" ]; then echo "$c $tn" >> "$out/tests.txt"; fi
    done <<< "$tl"
  fi
done < "$out/names.txt"
# Every bench, with its required-features comma-joined. pr_fast_cargo.sh asks cargo which of those features are on.
planned="$(jq -R -s 'split("\n") | map(select(. != ""))' "$out/names.txt")"
if benches="$(jq -r --argjson planned "$planned" '.packages[] | .name as $n | select($planned | index($n)) | .targets[]
      | select(.kind == ["bench"]) | [$n, .name, ((.["required-features"] // []) | join(","))] | map(select(. != ""))
      | join(" ")' \
    "$meta_file" 2>/dev/null)"; then
  printf '%s' "${benches:+$benches$'\n'}" > "$out/benches.txt"
fi
finish SOME "changed packages and their reverse dependencies"
