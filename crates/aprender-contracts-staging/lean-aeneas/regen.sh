#!/usr/bin/env bash
# regen.sh [--write] -- translate the Rust of this tree into Lean again and compare every byte.
#
# Needs AENEAS_BIN: the unpacked release nightly-2026.12.23-6aaefc2 of github.com/AeneasVerif/aeneas (it holds
# `charon` bea3fcc and `aeneas`), and the Rust toolchain that release names in its `rust-toolchain`:
#   rustup toolchain install nightly-2026-11-25 --profile minimal -c rustc-dev,llvm-tools,rust-src
# rc 0 the same, 1 different (or a tool failed), 2 no tools. --write puts the new files in place.
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/../../aprender-serve/src/quantize/q4k_chunk_sums.rs"
GEN="$HERE/ProvableContracts/Generated"
BIN="${AENEAS_BIN:-}"
if [ ! -x "$BIN/charon" ] || [ ! -x "$BIN/aeneas" ]; then
  echo "set AENEAS_BIN to the folder with charon and aeneas" >&2
  exit 2
fi
T="$(mktemp -d)" || exit 2
trap 'rm -r -- "$T"' EXIT
cp -- "$SRC" "$T/q4k_chunk_sums.rs" || exit 2
cd -- "$T" || exit 2
export PATH="$BIN:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-11-25
charon rustc --preset=aeneas --dest-file q4k_chunk_sums.llbc -- --crate-type=lib --edition=2021 q4k_chunk_sums.rs \
  > charon.log 2>&1 || { cat charon.log; exit 1; }
aeneas -backend lean q4k_chunk_sums.llbc -dest gen > aeneas.log 2>&1 || { cat aeneas.log; exit 1; }
if [ "${1:-}" = "--write" ]; then
  cp -- gen/Q4kChunkSums.lean q4k_chunk_sums.rs "$GEN/" || exit 1
fi
cmp -- gen/Q4kChunkSums.lean "$GEN/Q4kChunkSums.lean" || exit 1
cmp -- q4k_chunk_sums.rs "$GEN/q4k_chunk_sums.rs" || exit 1
echo "same: Q4kChunkSums.lean is what Aeneas makes from q4k_chunk_sums.rs"
