#!/usr/bin/env bash
# check_pv_bin_no_early_exit_pipe.sh - pv_bin_assert_fresh must accept a fresh pv
# whose `--version` output is LARGER than a pipe buffer.
#
# WHY: pv_bin.sh read the version with `printf ... | awk 'NR==1{...; exit}'`.
# awk exits after the first line; a large output then leaves printf with
# SIGPIPE (status 141). Under `pipefail` -- which the Makefile turns on for
# every recipe -- the substitution reports failure, the `|| var=""` fallback
# blanks the version, and a correct binary is refused as STALE. Reading the
# first line with awk and no early `exit` lets the producer finish.
#
# CI: this file runs through scripts/guard_tree.sh --no-cargo (the cargo-free guard
# subset, selected by a textual scan of each guard source).
# The fixture is synthesized, never the dev box's real pv: a fake binary that
# prints the identity line the real one prints, then ~1 MiB of further lines.
#
# Control: the same fake with a WRONG version must still be refused, so the
# check cannot pass by accepting everything.
case "${1:-}" in -h|--help) printf "Usage: %s (options: see the comment at the top)\n" "$0"; exit 2 ;; esac

set -euo pipefail

cd "$(dirname "$0")/.." || exit 1

fails=0
note() { printf 'OK  %s\n' "$*"; }
bad()  { printf 'FAIL: %s\n' "$*" >&2; fails=$((fails + 1)); }

TMP=$(mktemp -d)
cleanup() {
    if [ -n "${TMP:-}" ] && [ "$TMP" != / ] && [ -d "$TMP" ]; then
        rm -rf "$TMP"
    fi
}
trap cleanup EXIT

# Source ONLY the function definitions. Sourcing the whole file runs its
# load-time resolver, which builds the real pv (and is not what this check
# tests). Lines 1-872 are functions; the load-time block starts at 873.
head -n 872 scripts/pv_bin.sh > "$TMP/pv_bin_fns.sh"
# shellcheck source=/dev/null
. "$TMP/pv_bin_fns.sh" || { echo "cannot source the pv_bin.sh function block" >&2; exit 1; }

declared=$(pv_bin_declared_version) || declared=""
if [ -z "$declared" ]; then
    echo "FAIL: could not read the declared pv version" >&2
    exit 1
fi

# make_fake <path> <version>: identity line first, then > 64 KiB of output.
make_fake() {
    {
        printf '#!/usr/bin/env bash\n'
        printf 'if [ "${1:-}" = "--version" ]; then\n'
        printf '  echo "pv %s (aprender provable-contracts verifier)"\n' "$2"
        printf '  i=0; while [ "$i" -lt 20000 ]; do echo "extra line $i padding padding padding"; i=$((i + 1)); done\n'
        printf '  exit 0\n'
        printf 'fi\n'
        printf 'exit 0\n'
    } > "$1"
    chmod +x "$1"
}

fresh="$TMP/pv-fresh"
stale="$TMP/pv-stale"
make_fake "$fresh" "$declared"
make_fake "$stale" "0.0.1"

# The fresh binary must be ACCEPTED (rc 0) even though its output overflows a pipe.
rc=0
pv_bin_assert_fresh "$fresh" > "$TMP/fresh.out" 2>&1 || rc=$?
if [ "$rc" -eq 0 ]; then
    note "fresh pv with >64 KiB --version output is accepted"
else
    bad "fresh pv refused (rc=$rc) -- early-exit pipe turned a correct binary STALE; see $TMP/fresh.out"
    head -n 5 "$TMP/fresh.out" >&2 || true
fi

# The stale binary must still be REFUSED (control).
rc=0
pv_bin_assert_fresh "$stale" > "$TMP/stale.out" 2>&1 || rc=$?
if [ "$rc" -ne 0 ]; then
    note "stale pv (0.0.1) is still refused"
else
    bad "stale pv accepted -- the control failed, the check is vacuous"
fi

if [ "$fails" -ne 0 ]; then
    echo "check_pv_bin_no_early_exit_pipe: $fails failure(s)" >&2
    exit 1
fi
echo "check_pv_bin_no_early_exit_pipe: all checks passed"
