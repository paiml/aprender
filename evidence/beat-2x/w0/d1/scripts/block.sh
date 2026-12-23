#!/usr/bin/env bash
# usage: block.sh "<model> <mode> <text>" ...  : holds both GPU locks, runs the jobs two at a time
set -euo pipefail
mkdir -p /run/lock/fleet-gpu
exec 8>/run/lock/fleet-gpu/gpu.lock; flock -w 600 8
exec 9>/tmp/apr-gpu.lock; flock -w 600 9
printf '%s\n' "$@" | xargs -P 2 -I{} bash -c 'bash scripts/parity.sh $1' _ {}
