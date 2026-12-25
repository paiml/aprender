#!/usr/bin/env bash
# perf_ab.sh -- time the hot paths of this checkout against those of another commit.
#
#   make perf-ab BASE=main               every work case of crates/apr-cli/tests/perf_growth.rs
#   make perf-ab BASE=main CASE=gemm     the cases whose name holds "gemm"
#
# `make perf` counts work and passes or fails. This one measures seconds, so it sees what a count cannot
# (cache misses, AVX-512, threads), and it only reports: a wall time on a shared machine is no gate.
#
# Both sides are optimized builds, each with its own target directory, and the runs alternate so that a
# slow minute hits both. Each side runs its OWN case table; cases that only one side has are not compared.
# The first run compiles everything twice.
set -euo pipefail

base="${1:-}"
case_filter="${2:-}"
rounds="${PERF_AB_ROUNDS:-5}"
if [ -z "$base" ]; then
    echo "usage: make perf-ab BASE=<commit> [CASE=<name>]" >&2
    exit 64
fi
root="$(git rev-parse --show-toplevel)"
sha="$(git -C "$root" rev-parse --verify "${base}^{commit}")"
if ! git -C "$root" cat-file -e "${sha}:crates/apr-cli/tests/perf_growth.rs" 2>/dev/null; then
    echo "perf-ab: ${base} has no crates/apr-cli/tests/perf_growth.rs; choose a later commit" >&2
    exit 64
fi

work="$(mktemp -d)"
trap 'rm -rf "${work:?}"' EXIT
# Everything built stays below the target directory, the sources of BASE too: cargo rebuilds a crate
# whose path or file times change, so a fresh checkout each time would compile the whole workspace again.
target="${CARGO_TARGET_DIR:-$root/target}/perf-ab"
if [ -e "$target/base-src/.git" ]; then
    git -C "$target/base-src" checkout --quiet --detach "$sha"
else
    git -C "$root" worktree prune
    git -C "$root" worktree add --quiet --detach "$target/base-src" "$sha"
fi

# The path of the optimized test binary of the tree at $1, built into the target directory $2.
build() {
    (cd "$1" && CARGO_TARGET_DIR="$2" CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
        cargo test --release -p apr-cli --test perf_growth --no-run --message-format=json-render-diagnostics) |
        sed -n 's/.*"name":"perf_growth".*"executable":"\([^"]*\)".*/\1/p' | tail -n 1
}
echo "building ${base} (${sha:0:9}) and this checkout ..." >&2
old_bin="$(build "$target/base-src" "$target/base")"
new_bin="$(build "$root" "$target/here")"
if [ ! -x "$old_bin" ] || [ ! -x "$new_bin" ]; then
    echo "perf-ab: cargo built no perf_growth binary" >&2
    exit 1
fi

times() { # times SIDE BINARY
    APR_PERF_CASE="$case_filter" "$2" --ignored --exact print_times --nocapture --test-threads=1 |
        awk -v side="$1" -F '\t' '$1 ~ /perf-time$/ { print side "\t" $2 "\t" $3 }'
}
for ((i = 0; i < rounds; i++)); do
    times old "$old_bin"
    times new "$new_bin"
done >"$work/times"

awk -F '\t' '
    { k = $1 SUBSEP $2 }
    !(k in best) || $3 + 0 < best[k] { best[k] = $3 + 0 }
    !($2 in seen) { seen[$2] = 1; order[++n] = $2 }
    END {
        printf "%-30s %12s %12s %9s\n", "case (best of all runs)", "base ms", "here ms", "speedup"
        for (i = 1; i <= n; i++) {
            c = order[i]
            if (!(("old", c) in best) || !(("new", c) in best)) { printf "%-30s only on one side\n", c; continue }
            o = best["old", c]; w = best["new", c]; compared++
            printf "%-30s %12.4f %12.4f %8.2fx\n", c, o * 1000, w * 1000, o / w
        }
        if (!compared) { print "perf-ab: no case was compared" > "/dev/stderr"; exit 1 }
    }' "$work/times"
