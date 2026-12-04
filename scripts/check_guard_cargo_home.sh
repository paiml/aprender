#!/usr/bin/env bash
# check_guard_cargo_home.sh — case table for scripts/guard_cargo_home.sh, for the
# host-only rebuild probe (scripts/guard_host_rebuild.sh), and a wiring falsifier
# that the guard build runs under the job's own CARGO_HOME (ci/sections.yml).
#
# guard-cargo#m5 (main 35ccdafa1c, run 47346134311, rc=101) built pv in a container
# whose CARGO_HOME was the runner's root-owned /usr/local/cargo: the job's own
# GUARD_CARGO_HOME was never read, so cargo died with EACCES on a registry .crate.
# The job's cargo home is the one it creates and heals; a guard build must use it.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/.." && pwd)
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
expect_fail() { # label args...: must return non-zero and print nothing
    local label=$1 rc=0 out
    shift
    out=$(guard_cargo_home "$@" 2>/dev/null) || rc=$?
    if [ "$rc" -ne 0 ] && [ -z "$out" ]; then
        echo "ok    $label -> rc=$rc, no path"
    else
        echo "FAIL  $label: want rc!=0 and no path, got rc=$rc path=[$out]"
        fail=1
    fi
}

# 1. the case table: which cargo home a guard build gets
check /mnt/cargo-ci/home/main \
    "$(guard_cargo_home /mnt/cargo-ci/home/main /usr/local/cargo fake-home)" \
    "job cargo home beats a runner CARGO_HOME"
check /usr/local/cargo \
    "$(guard_cargo_home '' /usr/local/cargo fake-home)" \
    "no job cargo home: CARGO_HOME is used"
check fake-home/.cargo \
    "$(guard_cargo_home '' '' fake-home)" \
    "neither set: HOME/.cargo"

# 2. empty or missing inputs fail loudly, never a made-up path
expect_fail "empty HOME (all empty)" '' '' ''
expect_fail "empty HOME, job home set (HOME still required)" /mnt/job '' ''
expect_fail "HOME argument missing" '' ''
expect_fail "only one argument" ''
expect_fail "no arguments"

# 3. host-only rebuild probe: a failed build fails the probe, it never reads as 0 units
fakes=$(mktemp -d)
trap 'rm -rf "${fakes:?}"' EXIT
mkdir "$fakes/fail" "$fakes/ok"
cat >"$fakes/fail/cargo" <<'EOF'
#!/usr/bin/env bash
echo " Running \`rustc --crate-name stub\`"
echo "error: could not compile" >&2
exit 101
EOF
cat >"$fakes/ok/cargo" <<'EOF'
#!/usr/bin/env bash
echo " Running \`rustc --crate-name a\`"
echo " Running \`rustc --crate-name b\`"
echo " Running \`rustc --crate-name c\`"
exit 0
EOF
chmod +x "$fakes/fail/cargo" "$fakes/ok/cargo"
probe="$root/scripts/guard_host_rebuild.sh"

rc=0
out=$(PATH="$fakes/fail:$PATH" bash "$probe" "$fakes/ch" "$fakes/td" 2>/dev/null) || rc=$?
if [ "$rc" -ne 0 ] && [ -z "$out" ]; then
    echo "ok    failed host build -> probe fails (rc=$rc), no count"
else
    echo "FAIL  failed host build: want rc!=0 and no count, got rc=$rc count=[$out]"
    fail=1
fi
rc=0
out=$(PATH="$fakes/ok:$PATH" bash "$probe" "$fakes/ch" "$fakes/td" 2>/dev/null) || rc=$?
check 3 "$out" "clean host build counts its compile commands (rc=$rc)"
rc=0
out=$(bash "$probe" 2>/dev/null) || rc=$?
if [ "$rc" -ne 0 ] && [ -z "$out" ]; then
    echo "ok    probe with no arguments -> rc=$rc"
else
    echo "FAIL  probe with no arguments: want rc!=0, got rc=$rc count=[$out]"
    fail=1
fi

# 4. wiring falsifier: the guard build, the host probe and the host pinning step all run
#    under the job's $ch. Only LIVE lines count: a commented-out copy is not wiring.
sections="$root/ci/sections.yml"
has_line() { # file literal-line: 0 if a NON-COMMENT line of the file contains the literal
    # no grep -q here: under pipefail, -q's early exit SIGPIPEs the upstream grep and reads as a miss
    grep -v '^[[:space:]]*#' "$1" | grep -F -- "$2" >/dev/null
}
wired_in() { # label file literal-line
    if has_line "$2" "$3"; then
        echo "ok    $1"
    else
        echo "FAIL  $1: $2 lacks a live line: $3"
        fail=1
    fi
}
wired() { wired_in "$1" "$sections" "$2"; }

# 4a. the falsifier itself: a commented-out line must NOT satisfy it
commented=$(mktemp)
trap 'rm -rf "${fakes:?}" "${commented:?}"' EXIT
printf '%s\n' '      # export CARGO_HOME="$ch"' >"$commented"
if has_line "$commented" 'export CARGO_HOME="$ch"'; then
    echo "FAIL  a commented-out export counts as wiring"
    fail=1
else
    echo "ok    a commented-out export does not count as wiring"
fi

wired "job cargo home is the first choice" \
    'ch=$(guard_cargo_home "${GUARD_CARGO_HOME:-}" "${CARGO_HOME:-}" "${HOME:-}")'
wired "container build runs under the job cargo home" \
    '-e HOME="$HOME" -e CARGO_HOME="$ch"'
wired "host probe runs under the job cargo home" \
    'n=$(bash scripts/guard_host_rebuild.sh "$ch" "$td") || exit 1'
wired "host pinning step runs under the job cargo home (exported)" \
    'export CARGO_HOME="$ch"'
wired "this guard runs isolated (setsid --wait, #4133)" \
    'setsid --wait bash scripts/check_guard_cargo_home.sh'

if [ "$fail" = 0 ]; then
    echo "PASS: guard cargo home is the job's own, never a runner-owned CARGO_HOME"
else
    echo "FAIL: guard cargo home"
    exit 1
fi
