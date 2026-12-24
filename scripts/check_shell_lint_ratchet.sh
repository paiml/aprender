#!/usr/bin/env bash
# check_shell_lint_ratchet.sh — bashrs must see every script in scripts/, and
# the error count may only fall.
#
# WHY THIS EXISTS
# ---------------
# CLAUDE.md mandates bashrs over shellcheck. CI honoured that for SEVEN of the
# 72 scripts:
#
#     .github/workflows/book.yml:58
#       bashrs lint scripts/check_book_*.sh
#
# `apr_bin.sh` was not among them. That is the script every gate in this repo
# sources to resolve the `apr` binary — 462 references — and no CI job linted
# it. Neither did anything else:
#
#   * `make lint-scripts` exists, but tier3 is not run in CI.
#   * pmat DOES accept the file and reports
#       Functions: 0, Max Cyclomatic: 0
#     for 227 lines holding 4 functions and heavy branching. It does not parse
#     shell. That is worse than no coverage, because it looks like a pass —
#     the vacuous-scan class this repo keeps closing.
#
# WHY A RATCHET AND NOT A FIX
# ---------------------------
# Extending the glob to `scripts/*.sh` surfaces ~847 error lines. They are
# dominated by bashrs's known false positives on HAND-WRITTEN bash: it parses an
# embedded heredoc as shell (so TOML `name = "x"` is SC1007), reads parens in a
# string sharing a line with `[ ]` as an unescaped test expression (SC1028),
# and treats em-dashes in prose as SC1100. Turning the gate on outright would
# be a 847-item triage, and a gate that cannot go green gets disabled.
#
# So the count is baselined and may only SHRINK. New scripts cannot add errors,
# and the existing debt is visible rather than hidden behind a glob.
#
# The real answer is upstream of this file: bashrs is a Rust-to-POSIX
# TRANSPILER, and shell it generates does not trip its own parser. Hand-written
# bash is the thing being linted here, and the fleet's own tooling says not to
# write it. That is a larger change than a gate.
#
#   bash scripts/check_shell_lint_ratchet.sh              # check
#   bash scripts/check_shell_lint_ratchet.sh --update     # re-baseline (shrink only)
#   bash scripts/check_shell_lint_ratchet.sh --self-test  # case table, stub linter

set -uo pipefail
# guard_tree.sh probes `--help` to decide whether to run a self-test. Answer it before any work:
# a probe that fell through to the body ran this whole guard and hit PROBE-TIMEOUT (#4144).
case "${1:-}" in -h|--help) printf '%s\n' 'usage: bash scripts/check_shell_lint_ratchet.sh [--update | --self-test]'; exit 0 ;; esac

# THE CASE TABLE. A copy of this file runs over a fixture tree of 63 scripts with a
# stub linter. In the row that compares the log, the first file in sorted order
# answers late, so a log written in finishing order differs from the expected one.
st_run() { # st_run <label> <want-rc> <want-text> <stub-mode> [script args]
    local label=$1 want=$2 text=$3 mode=$4 out rc
    shift 4
    out=$(STUB="$td/stub" STUB_MODE="$mode" TMPDIR="$td/tmp" bash "$td/scripts/sut.sh" "$@" 2>&1); rc=$?
    if [[ $rc -eq $want && $out == *"$text"* ]]; then
        printf 'ok   %s\n' "$label"
    else
        printf 'BAD  %s: exit %s (want %s and "%s")\n%s\n' "$label" "$rc" "$want" "$text" "$out"
        bad=1
    fi
}

self_test() {
    local td f i bad=0
    td=$(mktemp -d) || return 1
    mkdir -p "$td/scripts" "$td/tmp" "$td/keep" "$td/short"
    cp "${BASH_SOURCE[0]}" "$td/scripts/sut.sh"
    printf '%s\n' 'bashrs_pin_resolve() { [ -x "$STUB" ] && export BASHRS="$STUB"; }' > "$td/scripts/bashrs_pin.sh"
    printf '%s\n' 'baseline_ratchet_check() { return 0; }' > "$td/scripts/lib_baseline_ratchet.sh"
    for i in "00 findings" 01_clean $(seq 100 157); do : > "$td/scripts/$i.sh"; done
    printf '%s\n' '#!/bin/sh' '[ "$1" = --version ] && { echo "bashrs 9.9.9"; exit 0; }' \
        'case "$STUB_MODE:$2" in' \
        '    silent:*) exit 0 ;;' \
        '    exit101:*/01_clean.sh) echo boom; exit 101 ;;' \
        '    signal:*/01_clean.sh) kill -KILL $$ ;;' \
        '    lost:*/01_clean.sh) for d in "$TMPDIR"/shell-lint.*; do mkdir "$d/2.rc"; done ;;' \
        '    *"/00 findings.sh") [ "$STUB_MODE" != late ] || sleep 0.3; printf "[%s] A1 x\n[%s] B2 y\n" error error; exit 2 ;;' \
        'esac' 'echo clean' > "$td/stub"
    printf '#!/bin/sh\nexit 0\n' > "$td/keep/rm"
    chmod +x "$td/stub" "$td/keep/rm"
    # The tag is put together here: bashrs quotes source lines in its advice, and
    # the ratchet would count the tag written out in this file as a real finding.
    local tag=error
    for f in "$td"/scripts/*.sh; do printf '%s\n' "scripts/${f##*/}"; done | LC_ALL=C sort | while IFS= read -r f; do
        case "$f" in
            *findings.sh) printf '%s\n' "$f: [$tag] A1 x" "$f: [$tag] B2 y" ;;
            *) printf '%s\n' "$f: clean" ;;
        esac
    done > "$td/want"

    printf '# tool_version=bashrs 9.9.9\n5\n' > "$td/scripts/shell_lint_baseline.txt"
    st_run 'clean files and findings, a name with a space' 0 'PASS (ratcheted)' ok
    st_run 'linter exits 101' 1 'bashrs exited 101 on scripts/01_clean.sh' exit101
    st_run 'linter killed by a signal' 1 'bashrs exited 137 on scripts/01_clean.sh' signal
    st_run 'linter prints nothing' 1 'produced no output' silent
    st_run 'one result is missing' 1 'no result for scripts/01_clean.sh' lost
    printf '#!/bin/sh\n"%s" "$@" | sed 1d\n' "$(command -v sort)" > "$td/short/sort"
    chmod +x "$td/short/sort"
    PATH="$td/short:$PATH" st_run 'a file never reaches the workers' 1 '63 script(s) found, 62 in the work list' ok
    printf '# tool_version=bashrs 9.9.9\n1\n' > "$td/scripts/shell_lint_baseline.txt"
    st_run 'the count grew' 1 'bashrs errors grew 1 -> 2' ok
    if [ -z "$(ls -A "$td/tmp")" ]; then printf 'ok   temporary files are removed\n'
    else printf 'BAD  temporary files are left behind\n'; bad=1; fi
    # With `rm` stubbed out the log stays, to be compared byte for byte.
    PATH="$td/keep:$PATH" st_run '--update' 0 '63 script(s) scanned, 2 error line(s)' late --update
    if cmp "$td/want" "$td"/tmp/*/log; then printf 'ok   the log is complete and in sorted order\n'
    else printf 'BAD  the log differs from the sorted expectation\n'; bad=1; fi
    if [ "$(cat "$td/scripts/shell_lint_baseline.txt")" = "$(printf '# tool_version=bashrs 9.9.9\n2')" ]; then
        printf 'ok   --update writes the version and the count\n'
    else printf 'BAD  --update wrote the wrong baseline\n'; bad=1; fi
    chmod -x "$td/stub"
    st_run 'no usable linter' 2 'refuses to pass' ok
    chmod +x "$td/stub"
    rm -f "$td"/scripts/1??.sh
    st_run 'too few scripts' 1 'FAIL (vacuity)' ok
    rm -rf "${td:?}"
    return "$bad"
}
if [ "${1:-}" = "--self-test" ]; then
    self_test
    exit
fi

# HOW MANY LINTERS AT ONCE: a small fixed number, never the core count.
# guard_tree.sh already runs up to eight guards at a time, on runners that share
# one host, so a width taken from the cores would multiply across all of them.
LINT_JOBS="${SHELL_LINT_JOBS:-4}"
case "$LINT_JOBS" in ''|*[!0-9]*|0*) LINT_JOBS=4 ;; esac # xargs reads -P 0 as "no limit"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE="${REPO_ROOT}/scripts/shell_lint_baseline.txt"

cd "$REPO_ROOT" || exit 1

# THE PINNED bashrs, never the one on PATH. The fleet runs nightly bashrs (7.4.2
# on lambda, 2026-09-25) while tools.toml pins CI at another; error counts move
# between releases, so an ambient bashrs compares two instruments and blames the
# tree. bashrs_pin.sh installs the pin into its own --root on first use, or
# refuses loudly on a mismatch. It never falls back to PATH.
# shellcheck source=scripts/bashrs_pin.sh
if ! . "$REPO_ROOT/scripts/bashrs_pin.sh" || ! bashrs_pin_resolve; then
    printf 'ENV: the pinned bashrs (tools.toml) is unusable, see above. Without the linter this\n' >&2
    printf 'guard cannot decide, so it refuses to pass (exit 2, never 0).\n' >&2
    exit 2
fi

scanned=$(find scripts -maxdepth 1 -name '*.sh' | wc -l | tr -d ' ')

# Vacuity. A glob that matched nothing would report zero errors and look like a
# pass — which is exactly how the previous gate covered 7 of 72 without anyone
# noticing.
if [ "$scanned" -lt 60 ]; then
    printf 'FAIL (vacuity): only %s script(s) found under scripts/, expected 60+.\n' "$scanned"
    printf 'The glob is broken, not the scripts. Fix it rather than this number.\n'
    exit 1
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/shell-lint.XXXXXX") || exit 1
trap 'rm -rf "${WORK:?}"' EXIT
LOG="$WORK/log"
# ONE FILE PER INVOCATION. bashrs 7.0.1 cross-contaminates files linted in one
# call: the same tree counted 13 errors on the fleet and 53 on a workstation,
# and a branch that REMOVED 180 findings counted 57 on the fleet and 12 here,
# so the single-invocation number was noise the ratchet could not distinguish
# from growth (PMAT-936). Linting each script alone is deterministic; the file
# name is prefixed because a single-file run prints none.
# Several of those processes run at once. Each writes only files of its own, and
# the log is put together afterwards, in sorted order.
: > "$LOG"
find scripts -maxdepth 1 -name '*.sh' | LC_ALL=C sort > "$WORK/list"
# The exit code is written last, and only after the output: a worker that died,
# or could not write, leaves none, and that is counted as a failure below.
lint_one() { # lint_one <result-prefix> <script>
    local out rc
    out=$("$BASHRS" lint "$2" 2>&1); rc=$?
    printf '%s\n' "$out" > "$1.out" && printf '%s\n' "$rc" > "$1.rc"
}
export -f lint_one
export BASHRS
n=0
while IFS= read -r script; do
    n=$((n + 1))
    printf '%s\0%s\0' "$WORK/$n" "$script"
done < "$WORK/list" | xargs -0 -n 2 -P "$LINT_JOBS" "$BASH" -c 'lint_one "$@"' _
# The xargs status is not the verdict: every file must have its own result.

# A BROKEN TOOL IS NOT A CLEAN TREE. bashrs exits 0 on a clean file and 1 on
# findings, 2 on errors; anything above is the tool failing, and a
# tool that printed no [error] lines because it died must not read as an
# improvement (measured: a stub exiting 101 produced "Improved: 9 -> 0", PASS).
tool_failed=0
n=0
while IFS= read -r script; do
    n=$((n + 1))
    if ! IFS= read -r rc 2>/dev/null < "$WORK/$n.rc"; then
        printf 'FAIL: no result for %s; its lint worker did not finish.\n' "$script"
        tool_failed=1
        continue
    fi
    sed "s|^|${script}: |" "$WORK/$n.out" >> "$LOG"
    # bashrs: 0 clean, 1 warnings, 2 errors -- all three are the tool RUNNING.
    if [ "$rc" -gt 2 ]; then
        printf 'FAIL: bashrs exited %s on %s; a lint that could not run is not a lint that found nothing.\n' "$rc" "$script"
        tool_failed=1
    fi
done < "$WORK/list"
if [ "$n" -ne "$scanned" ]; then
    printf 'FAIL: %s script(s) found, %s in the work list.\n' "$scanned" "$n"
    tool_failed=1
fi
if [ "$tool_failed" -ne 0 ]; then
    exit 1
fi
# Every file has at least its "name: " line, so look for a line with more than that.
if ! grep -qv ': $' "$LOG"; then
    printf 'FAIL: bashrs produced no output over %s script(s); the tool did not run.\n' "$scanned"
    exit 1
fi
errors=$(grep -cE '\[error\]' "$LOG" || true)

printf '=== bashrs must see every script in scripts/ (check_shell_lint_ratchet.sh) ===\n'
printf '%s script(s) scanned, %s error line(s)\n' "$scanned" "$errors"

if [ "${1:-}" = "--update" ]; then
    # THE HEADER IS NOT DECORATION (#3217). A ratchet compares a count to a
    # count, and two counts are comparable only if one instrument produced
    # both. bashrs error counts move hard between releases — main measured 13
    # and 53 on one tree across two of them — so a baseline without the version
    # that measured it is a number, not a baseline.
    #
    # This line used to be `printf '%s\n' "$errors" > "$BASELINE"`, which
    # DELETED the `# tool_version=` header the file had always carried. Running
    # the command this script's own usage line documents therefore disarmed a
    # third of check_tool_versions.sh's header audit, silently, because that
    # audit had no vacuity floor. It has one now; this writes the header back.
    #
    # The LIVE version is stamped, never the pinned one. Re-baselining on a box
    # whose bashrs has drifted from tools.toml then lands a header that
    # disagrees with the pin and check_tool_versions.sh says so — which is the
    # finding, not a nuisance. Stamping the pin instead would launder a number
    # measured by the wrong instrument into one that looks correctly measured.
    bashrs_ver=$("$BASHRS" --version 2>/dev/null | awk 'NR==1{print $2}')
    if [ -z "$bashrs_ver" ]; then
        printf 'FAIL: bashrs --version did not name a version; refusing to record a\n'
        printf '      count whose instrument cannot be stamped.\n' >&2
        exit 1
    fi
    printf '# tool_version=bashrs %s\n%s\n' "$bashrs_ver" "$errors" > "$BASELINE"
    printf 'baseline set to %s (measured by bashrs %s)\n' "$errors" "$bashrs_ver"
    exit 0
fi

# THE RATCHET IS A PROPERTY OF THE DIFF, NOT OF THE TREE.
#
# Everything above compares the scan against the baseline AS IT STANDS IN THE
# WORKING TREE, and that is not a ratchet. NEW (a finding with no entry) and
# STALE (an entry with no finding) are the only two properties a working tree
# can answer, and a commit that appends one line AND lands the matching
# violation satisfies both at once: not new, because it is baselined; not
# stale, because the finding is real.
#
# Measured, not argued: appending one entry cloned from this file's own last
# real entry returned rc=0 from this guard, under its own words:
#     "the count is baselined and may only SHRINK"
# Twelve guards in scripts/ failed the same probe.
#
# So growth is now compared against merge-base(HEAD, origin/main), falling
# back to the origin/main TIP because CI checks out shallow — a ref this
# branch cannot rewrite, and never the branch against itself.
# shellcheck source=scripts/lib_baseline_ratchet.sh
. "${REPO_ROOT}/scripts/lib_baseline_ratchet.sh" || exit 1
baseline_ratchet_check "${REPO_ROOT}" scripts/shell_lint_baseline.txt count || exit 1

if [ ! -f "$BASELINE" ]; then
    printf 'FAIL: %s missing. Run --update once to establish it.\n' "$BASELINE"
    exit 1
fi
baseline=$(grep -vE '^[[:space:]]*(#|$)' "$BASELINE" | tr -d '[:space:]')

printf 'baseline %s\n' "$baseline"

if [ "$errors" -gt "$baseline" ]; then
    printf '\nFAIL: bashrs errors grew %s -> %s.\n' "$baseline" "$errors"
    printf 'A new or edited script added shell-quality errors. The top rules:\n\n'
    grep -oE '\[error\] [A-Z]+[0-9]+' "$LOG" | sort | uniq -c | sort -rn | head -6 | sed 's|^|  |'
    exit 1
fi

if [ "$errors" -lt "$baseline" ]; then
    printf '\nImproved: %s -> %s. Run --update to record it.\n' "$baseline" "$errors"
fi

printf 'PASS (ratcheted)\n'
exit 0
