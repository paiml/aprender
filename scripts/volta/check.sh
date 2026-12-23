#!/usr/bin/env bash
# Check the PTX of our kernels with Volta, without a GPU: data races, deadlocks,
# equality with a reference kernel, and planted mistakes that must be caught.
#
#   scripts/volta/check.sh            write the PTX with cargo, then check it
#   scripts/volta/check.sh PTX_DIR    check PTX that is already written
#
# Volta reads the values as real numbers and only the sizes given in rows.sh:
# it says nothing about NaN, rounding or other sizes.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
if [ "$#" -gt 0 ]; then
    ptx=$(cd "$1" && pwd)
else
    ptx=$(mktemp -d)
    chmod 755 "$ptx"
    VOLTA_PTX_DIR="$ptx" cargo test --manifest-path "$here/../../Cargo.toml" \
        -p aprender-gpu --features cuda --test volta_ptx -- --ignored
fi
image=aprender-volta:c09155917ae4
ref=$(cd "$here/../../crates/aprender-gpu/tests/volta_ref" && pwd)
docker build --tag "$image" "$here"
docker run --rm --network none --volume "$ptx:/ptx:ro" --volume "$ref:/opt/ref:ro" "$image"
