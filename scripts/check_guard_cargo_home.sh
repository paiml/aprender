#!/usr/bin/env bash
# check_guard_cargo_home.sh — case table for scripts/guard_cargo_home.sh.
#
# guard-cargo#m5 (main 35ccdafa1c, run 47346134311, rc=101) built pv in a container
# whose CARGO_HOME was the runner's root-owned /usr/local/cargo: the job's own
# GUARD_CARGO_HOME was never read, so cargo died with EACCES on a registry .crate.
# The job's cargo home is the one it creates and heals; a guard build must use it.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$here/guard_cargo_home.sh" || exit 1

fail=0
check() { # want got label
    if [ "$2" = "$1" ]; then
        echo "ok    $3 -> $2"
    else
        echo "FAIL  $3: want $1, got $2"
        fail=1
    fi
}

check /mnt/cargo-ci/home/main \
    "$(guard_cargo_home /mnt/cargo-ci/home/main /usr/local/cargo /home/r)" \
    "job cargo home beats a runner CARGO_HOME"
check /usr/local/cargo \
    "$(guard_cargo_home '' /usr/local/cargo /home/r)" \
    "no job cargo home: CARGO_HOME is used"
check /home/r/.cargo \
    "$(guard_cargo_home '' '' /home/r)" \
    "neither set: HOME/.cargo"
check /home/r/.cargo \
    "$(guard_cargo_home '' '' /home/r)" \
    "empty CARGO_HOME reads as unset (cargo does too)"

if [ "$fail" = 0 ]; then
    echo "PASS: guard cargo home is the job's own, never a runner-owned CARGO_HOME"
else
    echo "FAIL: guard cargo home"
    exit 1
fi
