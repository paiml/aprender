#!/usr/bin/env bash
# Falsifier for three red nightlies whose cause was the host, not the code (2026-11-09 five-whys):
#  deep:    every deep job of nightly.yml points TMPDIR at RUNNER_TEMP before its disk guard. A host's /tmp
#           is a 28 GiB tmpfs under the 38 GiB floor, while the checkout disk had 209 GiB (run 42537290407).
#  conleche: the controls run lean4export under `elan run "$TC"`. Run bare, its `lean` child resolves the
#           elan proxy outside any lean-toolchain, and a fresh ELAN_HOME has no default (run 42543242566).
#  ladder:  an unwritable lean cache DECLINES (exit 2, names the host), never a bare `set -e` exit 1
#           (yoga-build, run 42536048000: "mkdir: cannot create directory ... Permission denied").
# usage: falsify_red_nightlies.sh [--mutants]
set -euo pipefail
cd "$(dirname "$0")/../.."
DEEP=.github/workflows/nightly.yml
DEEP_JOBS="deep-doctests deep-nodefault deep-bins-smoke"
CL=crates/aprender-contracts-staging/lean/conleche.sh
SEC=ci/sections.yml
PL=.github/workflows/nightly-quality.yml
PL_JOB=provable-ladder-nightly

# job_block <file> <job>: the lines of one job, so another job cannot satisfy a row. Missing is red, by name.
job_block() {
    [ -f "$1" ] || { echo "FAIL job $2: $1 is missing" >&2; return 1; }
    awk -v j="  $2:" '/^ ? ?[^ #]/ { on = ($0 == j); if (on) found = 1 } on; END { exit !found }' "$1" \
        || { echo "FAIL job $2: not in $1" >&2; return 1; }
}

# deep_ok <file>: in each deep job the TMPDIR export comes before the disk-guard step
deep_ok() {
    local job block rc=0
    for job in $DEEP_JOBS; do
        block="$(job_block "$1" "$job")" || { rc=1; continue; }
        awk '
            /TMPDIR=\$RUNNER_TEMP/ && /GITHUB_ENV/ && !/^[[:space:]]*#/ { seen = 1 }
            /deep_disk_guard\.sh/ && !/^[[:space:]]*#/ { if (!seen) bad = 1; guards++ }
            END { exit (bad || !guards) }
        ' <<< "$block" || { echo "FAIL job $job in $1: no disk guard after TMPDIR=\$RUNNER_TEMP" >&2; rc=1; }
    done
    return "$rc"
}

# conleche_ok <file>: no control export runs the exporter outside elan run "$TC"
conleche_ok() {
    grep -qE 'elan run "\$TC" "\$EXPORTER" "\$m"' "$1" || return 1
    # one awk, no pipe into grep -q (check_no_pipe_into_grep_q.sh)
    if awk '/^[^#]*"\$EXPORTER" "\$m"/ && !/elan run "\$TC"/ { bad = 1 } END { exit !bad }' "$1"; then return 1; fi
}

# ladder_ok <file>: the cache mkdir declines on failure and the cache must be writable
ladder_ok() {
    grep -qE '^[[:space:]]*mkdir -p "\$cache" 2>/dev/null && \[ -w "\$cache" \] \|\| decline ' "$1" || return 1
    if grep -qE '^[[:space:]]*mkdir -p "\$cache"$' "$1"; then return 1; fi
}

# elan_ok <file>: the ladder nightly installs a sha256-checked elan BEFORE fat_driver runs the section (#6796)
elan_ok() {
    local block
    block="$(job_block "$1" "$PL_JOB")" || return 1
    if grep -qE "elan-init.* --default-toolchain none" <<< "$block" \
        && grep -qE 'ELAN_SHA256 .*sha256sum -c' <<< "$block" \
        && awk '/elan-init/ && !s { e = NR } /fat_driver\.py run/ && !s { f = NR; s = 1 } END { exit !(e && f && e < f) }' <<< "$block"
    then return 0; fi
    echo "FAIL job $PL_JOB in $1: no sha256-checked elan before fat_driver run" >&2
    return 1
}

check() {
    local rc=0
    deep_ok "$DEEP" || { echo "FAIL deep: a deep job of $DEEP runs its disk guard without TMPDIR=\$RUNNER_TEMP first"; rc=1; }
    conleche_ok "$CL" || { echo "FAIL conleche: a control exports outside elan run \"\$TC\""; rc=1; }
    ladder_ok "$SEC" || { echo "FAIL ladder: an unwritable lean cache does not decline"; rc=1; }
    elan_ok "$PL" || { echo "FAIL ladder-elan: the ladder nightly does not provision elan before the section"; rc=1; }
    [ "$rc" = 0 ] && echo "PASS: deep TMPDIR, conleche elan run, ladder cache decline, ladder elan provision"
    return "$rc"
}

mutants() {
    local d rc=0 job fn f
    d=$(mktemp -d -p "${RUNNER_TEMP:-${TMPDIR:-/tmp}}") || exit 2
    trap 'rm -rf -- "${d:?}"' RETURN
    # deep: drop each job's TMPDIR export in turn
    for job in $DEEP_JOBS; do
        awk -v j="  $job:" '/^ ? ?[^ #]/ { on = ($0 == j) } !(on && /TMPDIR=\$RUNNER_TEMP/)' "$DEEP" > "$d/m"
        if deep_ok "$d/m" 2> /dev/null; then echo "MUTANT SURVIVED: deep $job without TMPDIR"; rc=1; fi
    done
    # the job is gone, the file is gone, the words stand only in another job: each red, and by name
    named_red() { # named_red <check> <file> <label>
        local out
        if out="$("$1" "$2" 2>&1)" || [[ $out != *"job $job"* ]]; then echo "MUTANT SURVIVED: $job, $3"; rc=1; fi
    }
    for job in $DEEP_JOBS $PL_JOB; do
        if [ "$job" = "$PL_JOB" ]; then fn=elan_ok f=$PL; else fn=deep_ok f=$DEEP; fi
        sed "s/^  $job:\$/  $job-gone:/" "$f" > "$d/m"
        named_red "$fn" "$d/m" "job block missing"
        named_red "$fn" "$d/no-such.yml" "file missing"
        { sed "s/^  $job:\$/  decoy:/" "$f"; printf '  %s:\n    runs-on: x\n' "$job"; } > "$d/m"
        named_red "$fn" "$d/m" "words only in another job"
    done
    sed -E 's#elan run "\$TC" "\$EXPORTER"#"$EXPORTER"#' "$CL" > "$d/m"
    if conleche_ok "$d/m"; then echo "MUTANT SURVIVED: conleche bare exporter"; rc=1; fi
    { cat "$CL"; printf '%s\n' '"$EXPORTER" "$m" > "$d/$m.ndjson"'; } > "$d/m"
    if conleche_ok "$d/m"; then echo "MUTANT SURVIVED: conleche one bare exporter beside elan run"; rc=1; fi
    sed -E 's#mkdir -p "\$cache" 2>/dev/null && \[ -w "\$cache" \] \|\| decline .*#mkdir -p "$cache"#' "$SEC" > "$d/m"
    if ladder_ok "$d/m"; then echo "MUTANT SURVIVED: ladder bare mkdir"; rc=1; fi
    sed -E "/elan-init/d" "$PL" > "$d/m"
    if elan_ok "$d/m" 2> /dev/null; then echo "MUTANT SURVIVED: ladder nightly no elan install"; rc=1; fi
    sed -E "/sha256sum -c/d" "$PL" > "$d/m"
    if elan_ok "$d/m" 2> /dev/null; then echo "MUTANT SURVIVED: ladder nightly unchecked elan"; rc=1; fi
    sed -E '/ELAN_SHA256 .*sha256sum -c/d' "$PL" > "$d/m"
    if elan_ok "$d/m" 2> /dev/null; then echo "MUTANT SURVIVED: ladder nightly elan unchecked, jq checksum stays"; rc=1; fi
    echo "mutants: $([ "$rc" = 0 ] && echo killed || echo SURVIVED)"
    return "$rc"
}

case "${1:-}" in
    --mutants) mutants ;;
    *) check ;;
esac
