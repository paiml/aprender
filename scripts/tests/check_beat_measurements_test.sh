#!/usr/bin/env bash
# Tests of scripts/check_beat_measurements.sh, each in a tree of its own.
# The case that made this file: the workflow it reads was removed, and the check
# ended red without a word, whatever the speed tests had measured.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
GUARD=scripts/check_beat_measurements.sh
WORK=$(mktemp -d)
trap '[ -n "${WORK:-}" ] && rm -rf "${WORK:?}"' EXIT
fails=0

# tree NAME: a tree whose workflow runs one speed test, and a log with its measurement
tree() {
    local t="$WORK/$1"
    mkdir -p "$t/scripts" "$t/.github/workflows" "$t/crates/c/tests"
    cp "$ROOT/$GUARD" "$t/scripts/"
    echo '        run: cargo test -p c --test beat_x_speed' > "$t/.github/workflows/nightly-quality.yml"
    echo 'println!("BEAT-X-SPEED: ratio");' > "$t/crates/c/tests/beat_x_speed.rs"
    echo 'BEAT-X-SPEED: apr=1ms other=2ms ratio=0.5' > "$t/log"
    echo "$t"
}

# expect WANTED_RC WANTED_TEXT TREE CASE
expect() {
    local rc=0 out
    out=$(bash "$3/$GUARD" "$3/log" 2>&1) || rc=$?
    if [ "$rc" -eq "$1" ] && grep -qF -- "$2" <<<"$out"; then
        echo "ok    $4"
    else
        echo "FAIL  $4: rc=$rc, wanted $1 with '$2'; said: $out"
        fails=$((fails + 1))
    fi
}

t=$(tree green)
expect 0 "all 1 speed beats reported" "$t" "a measured beat is green"

t=$(tree dark)
echo "nothing" > "$t/log"
expect 1 "NO MEASUREMENT REPORTED" "$t" "a beat without a measurement is red"

t=$(tree no-workflow)
rm "$t/.github/workflows/nightly-quality.yml"
expect 2 "nightly-quality.yml is missing" "$t" "a missing workflow is red and says so"

t=$(tree no-beat)
echo "        run: true" > "$t/.github/workflows/nightly-quality.yml"
expect 2 "found no '--test beat_*'" "$t" "a workflow without a beat is red and says so"

t=$(tree no-marker)
echo "fn main() {}" > "$t/crates/c/tests/beat_x_speed.rs"
expect 1 "no BEAT-* marker" "$t" "a test without a marker is red and says so"

t=$(tree no-log)
rm "$t/log"
expect 1 "no measurement log" "$t" "a missing log is red"

# The real workflow of this repo still names beats.
named=$(grep -cE -- '--test[[:space:]]+beat_' "$ROOT/.github/workflows/nightly-quality.yml" || true)
if [ "${named:-0}" -gt 0 ]; then
    echo "ok    the real workflow names $named beats"
else
    echo "FAIL  the real workflow names no beat"
    fails=$((fails + 1))
fi

[ "$fails" -eq 0 ] || { echo "$fails case(s) failed"; exit 1; }
echo "all cases passed"
