#!/usr/bin/env bash
# guard_host_rebuild.sh CARGO_HOME TARGET_DIR — the host-only second build of the
# guard-cargo verifier (ci/sections.yml, "The release runner must not resolve a
# verifier through PATH"). It proves the container build primed the same target:
# the host build must compile nothing new.
#
# Prints the number of compile commands cargo ran (' Running `' lines) on stdout.
# The build's status is read BEFORE the count: a failed build exits 1 with no count,
# so it can never read as "0 units" and pass the probe.
set -euo pipefail

ch=${1:?CARGO_HOME argument required}
td=${2:?TARGET_DIR argument required}
log=$(mktemp)
trap 'rm -f "$log"' EXIT

if ! CARGO_HOME="$ch" CARGO_TARGET_DIR="$td" cargo build -v -p aprender-contracts-cli --bin pv --bin pv-sat --features update-check,build-sha >"$log" 2>&1; then
    tail -n 40 "$log" >&2
    echo "FAIL  host-only second build failed; no unit count" >&2
    exit 1
fi
grep -c ' Running `' "$log" || true
