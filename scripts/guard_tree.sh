#!/usr/bin/env bash
#
# guard_tree.sh -- run every scripts/check_*.sh guard and report EVERY
# failure, not just the first (BSE-01, PMAT-1062).
#
# WHY THIS EXISTS
# ---------------
# .github/workflows/ci.yml's `guard-runner-labels` job invokes ~110
# scripts/check_*.sh guards as ~110 separate GitHub Actions steps. GitHub
# Actions steps are fail-fast by construction: the first failing step stops
# the job, so a PR that breaks guard #3 never learns whether guards #4-110
# also broke. This script removes that ordering dependency: it runs every
# guard in the universe, collects every result, prints one row per guard,
# and exits 1 only after every guard has had a chance to run.
#
# THE UNIVERSE IS NEVER A WRITTEN LIST
# -------------------------------------
# `guard_universe()` is exactly `git ls-files 'scripts/check_*.sh'`. A
# hand-maintained list drifts the moment someone adds or removes a guard
# script without also touching the list -- this script cannot go stale that
# way because it has no list to go stale.
#
# THE CARGO-FREE SUBSET
# ----------------------
# `--no-cargo` (and `--list --no-cargo`) restrict the universe to guards
# whose OWN source never contains a bare `cargo ` token:
# `grep -LE '(^|[^a-z_-])cargo '`. This is a purely textual test over the
# guard's source -- it does not execute anything to classify it -- so ci.yml
# can run this subset on a bare runner with no cargo/docker toolchain and
# guard_tree.sh's classification can never independently drift from a
# hand-copied list living in the workflow.
#
# THE INVOCATION FORM IS `bash <guard>`, NOT `<guard>`
# -----------------------------------------------------
# Ten of the 96 tracked guards are mode 100644 (`git ls-files -s
# 'scripts/check_*.sh'`), because ci.yml has always invoked them as
# `bash scripts/check_X.sh` and the executable bit therefore never mattered.
# Exec'ing the path directly turned those ten into `Permission denied` FAIL
# rows -- a red row for a guard that never ran, which is the one failure a
# run-all runner may not produce. Measured before the fix: 3 of the 47
# cargo-free guards (check_assertions_exclude, check_baseline_ratchets,
# check_workflow_path_filters) failed this way while ci.yml ran all three
# green. The `--help` probe uses the same form for the same reason.
#
# SELF-TEST DETECTION
# --------------------
# A guard "advertises --self-test" when its own `--help` output contains the
# literal substring `self-test`. Detection captures `"$g" --help 2>&1` into a
# variable and greps the variable with `grep -c` -- NEVER `<producer> |
# grep -q`, which SIGPIPEs the producer under `pipefail` and can read a real
# match as a false negative (paiml/infra feedback_pipefail_...). A guard that
# advertises self-test gets TWO rows: `[self-test]` (run first) and `[run]`.
# A guard that does not gets one `[run]` row.
#
# FOUR KINDS OF GUARD THIS RUNNER MUST NOT RUN BARE
# ---------------------------------------------------
# "Run every guard" is only true of guards a bare invocation can run at all,
# and there are four populations for which it is false. All four are
# DERIVED from the oracle that already owns the answer -- neither is a name
# list here, because a second hand-maintained list is the defect this whole
# file exists to avoid.
#
#   1. ARGUMENT- OR ENV-WIRED. `check_beat_measurements.sh <beat-log>` in
#      beat-speed-nightly.yml, `check_pr_review_arm4.sh` under a step `env:`
#      carrying PR_NUMBER in pr-review-quorum.yml, `check_receipt_complete.sh
#      --dag <path>` in ci.yml. Run bare these FAIL, and a red row for a guard
#      that was never given its input is the one failure a run-all runner may
#      not produce (the same reason mode-644 guards are run through `bash`).
#      The oracle is the workflows themselves: a guard whose EVERY invocation
#      across .github/workflows/*.yml carries an argument or sits in a step
#      with an `env:` block is `skipped: ... wired-with-args in <workflow>`.
#      One row, never a failure -- it IS wired, just not by this runner.
#
#   2. RELEASE-TIME. scripts/check_no_timing_in_required.sh holds the registry
#      of guards that assert a DURATION and may therefore never reach a
#      required status check (aprender#2671: eleven wall-clock assertions have
#      failed in one, and one ratio rewrite blocked all nine open PRs). This
#      dispatcher runs inside a required job, so running them here would
#      re-create by DISPATCH exactly what that guard forbids by NAME. The
#      registry is read with `check_no_timing_in_required.sh --list`, so the
#      two can never disagree, and that guard now also asserts this run set
#      does not contain its registry -- deleting the skip below turns it RED.
#
#   3. WIRED ELSEWHERE. `check_book_cli_parity.sh` is bare-invoked only in
#      book.yml (PMAT-1062), after that workflow builds `apr` -- a binary
#      this dispatcher's `--no-cargo` step, running inside ci.yml, has no
#      reason to have on PATH. ci.yml never names the guard at all. Running
#      it here duplicates a guard another workflow already owns and fails it
#      for a reason that workflow was written to avoid. The oracle is the
#      same workflow scan as rule 1: a guard with a BARE invocation somewhere
#      and NO invocation of any kind (bare or ARG) in ci.yml is
#      `skipped: ... wired-elsewhere <workflow>` -- one row, still wired,
#      just not by this dispatcher. A guard invoked in ci.yml AND elsewhere
#      still runs; a guard invoked nowhere (dark) still runs -- neither case
#      matches "no invocation in ci.yml AND a bare invocation elsewhere".
#
#   4. UNWIRED-BASELINE. scripts/unwired_guards_baseline.txt (owned by
#      check_guards_are_wired.sh, PMAT-1062) is the shrink-only ledger of
#      guards already accepted as reached by no workflow. A name in it is a
#      known, argued-about gap, not something this run-all dispatcher should
#      turn into a fresh required-check failure. The oracle is the ledger
#      file itself, read the same way check_guards_are_wired.sh's own ratchet
#      reads it: `skipped: ... unwired-baseline (shrink-only ledger)`. The
#      ledger can only shrink (baseline_ratchet_check), so this skip
#      population can only shrink with it; removing an entry from the ledger
#      makes this dispatcher run that guard again.
#
# USAGE
# -----
#   scripts/guard_tree.sh                     run every guard
#   scripts/guard_tree.sh --no-cargo          run only the cargo-free subset
#   scripts/guard_tree.sh --cargo-only        run only the cargo-using subset
#   scripts/guard_tree.sh --dry-run           print run:/skipped: rows, run nothing
#   scripts/guard_tree.sh --list              print the guard universe
#   scripts/guard_tree.sh --list --no-cargo   print the cargo-free subset
#   scripts/guard_tree.sh --list --cargo-only print the cargo-using subset
#
# `--list` prints the raw SUBSET (the cargo classification only); `--dry-run`
# prints the DECISION (subset minus the two skip populations above). Readers
# that want "what does CI actually execute" must ask --dry-run: that is what
# check_guards_are_wired.sh and check_no_timing_in_required.sh both do, so a
# guard this runner skips is never reported as wired by it.

set -uo pipefail

# Resolved BEFORE the cd below, because the pool re-executes this very file as
# its own worker (`--internal-run-one=`) and $0 may be a relative path.
SELF="$(cd "$(dirname "$0")" 2>/dev/null && pwd)/$(basename "$0")"

REPO_ROOT="$(git rev-parse --show-toplevel)" || exit 1
cd "$REPO_ROOT" || exit 1

# HOW MANY GUARDS RUN AT ONCE (PMAT-1098, row 67-E3).
#
# Bounded, not $(nproc): the clean-room pool is SIXTEEN runners on ONE 32-core
# host (feedback_ci_fleet_is_shared_across_repos), so a per-job -P of 48 is a
# fleet-wide denial of service dressed up as a speed-up. 8 is the cap; a
# smaller box gets its own core count. GUARD_TREE_JOBS overrides for a case
# table that needs a known width.
default_jobs() {
    local n
    n="$(nproc 2>/dev/null)" || n=4
    case "$n" in ''|*[!0-9]*) n=4 ;; esac
    [ "$n" -gt 8 ] && n=8
    [ "$n" -lt 1 ] && n=1
    printf '%d\n' "$n"
}
GUARD_TREE_JOBS="${GUARD_TREE_JOBS:-$(default_jobs)}"
case "$GUARD_TREE_JOBS" in ''|*[!0-9]*|0) GUARD_TREE_JOBS=1 ;; esac

# A HUNG GUARD IS NAMED, NOT WAITED OUT (0.71 row 25). Rows are printed only
# after the whole pool finishes, so one guard that never returned held the step
# silent until the job's own deadline killed it -- 3469 s on one runner, 3572 s
# on another -- and the log could not say which guard it was. Two mechanisms:
#   * every check (a guard's --self-test and its run, separately) gets
#     GUARD_TREE_GUARD_TIMEOUT seconds, then is killed and reported as
#     `FAIL  <guard> [<row>]` with a TIMEOUT line. A timeout is a FAILURE,
#     never a skip. Default 2400: above the slowest green guard measured
#     (1862 s for both rows of check_ci_push_reuse.sh, x86-main, 2026-10-08),
#     below the 3600 s the fat driver gives this section;
#   * every GUARD_TREE_HEARTBEAT seconds (default 300) a `still running:` line
#     on stderr names each check that has not returned, so a job killed from
#     outside still leaves the name in the log.
GUARD_TREE_GUARD_TIMEOUT="${GUARD_TREE_GUARD_TIMEOUT:-2400}"
case "$GUARD_TREE_GUARD_TIMEOUT" in ''|*[!0-9]*|0) GUARD_TREE_GUARD_TIMEOUT=2400 ;; esac
GUARD_TREE_HEARTBEAT="${GUARD_TREE_HEARTBEAT:-300}"
case "$GUARD_TREE_HEARTBEAT" in ''|*[!0-9]*|0) GUARD_TREE_HEARTBEAT=300 ;; esac

# A bare `cargo ` token: not preceded by a lowercase letter, underscore or
# hyphen (so `sccache`, `rustc-sccache`, `cargo-ci` in a path do not count),
# and followed by a space (so `cargo` alone, e.g. a comment fragment, does
# not count either -- it must look like an invocation).
CARGO_RE='(^|[^a-z_-])cargo '

guard_universe() {
    git ls-files 'scripts/check_*.sh'
}

cargo_free_universe() {
    # xargs -r: never invoke grep with zero files (empty universe).
    guard_universe | xargs -r grep -LE "$CARGO_RE"
}

cargo_only_universe() {
    guard_universe | xargs -r grep -lE "$CARGO_RE"
}

usage() {
    printf 'usage: %s [--list | --dry-run] [--no-cargo | --cargo-only]\n' "$0" >&2
    exit 2
}

list_mode=0
dry_run=0
subset=all
run_one_spec=""
for arg in "$@"; do
    case "$arg" in
        --list) list_mode=1 ;;
        --dry-run) dry_run=1 ;;
        --no-cargo) subset=no-cargo ;;
        --cargo-only) subset=cargo-only ;;
        # INTERNAL, and deliberately unadvertised in usage(): this is the
        # script re-entering itself as ONE guard's worker under the xargs
        # pool. `<index>:<guard path>` -- the index fixes the guard's place in
        # the output, which is decided by the plan and never by finish order.
        --internal-run-one=*) run_one_spec="${arg#*=}" ;;
        *) usage ;;
    esac
done

universe_for_subset() {
    case "$subset" in
        no-cargo) cargo_free_universe ;;
        cargo-only) cargo_only_universe ;;
        all) guard_universe ;;
    esac
}

if [ "$list_mode" -eq 1 ]; then
    universe_for_subset
    exit 0
fi

# advertises_self_test G -- does guard G's --help output mention "self-test"?
#
# A guard that does not understand --help at all just runs its normal body
# (most guards fall through an argv `case` to a usage/die message that itself
# echoes the flags it accepts, per this repo's convention -- see
# check_contract_test_binding.sh's `case "${1:-}" in ... *) die "usage: $0
# [--self-test | --update-baseline]" ;; esac`). Either way this call's
# output is captured and never executed a second time for detection alone.
#
# BOUNDED (#4046). A guard that ignores --help runs its WHOLE body here, and that
# doubled the slowest guard's worker (the CRUX judge: ~11 min probe + ~11 min run)
# until guard-tree hit its 30-min job timeout. The probe now gets
# GUARD_TREE_HELP_TIMEOUT seconds (default 10). A timeout counts as "does not
# advertise --self-test" and is REPORTED BY NAME in the guard's rows, so the next
# guard that ignores --help is visible instead of silently costing a second run.
advertises_self_test() {
    g="$1"
    help_out="$(timeout "${GUARD_TREE_HELP_TIMEOUT:-10}" bash "$g" --help 2>&1)"
    if [ "$?" = 124 ]; then
        printf 'PROBE-TIMEOUT %s: --help ran past %ss (the guard ignores --help and ran its body)\n' \
            "$g" "${GUARD_TREE_HELP_TIMEOUT:-10}" >> "${w_rows:-/dev/stderr}"
        return 124
    fi
    n="$(grep -c -- 'self-test' <<<"$help_out")"
    [ "${n:-0}" -gt 0 ]
}

# ---------------------------------------------------------------------------
# THE WORKER -- ONE GUARD, ITS OWN FILES, NO SHARED STDOUT (PMAT-1098, 67-E3)
#
# Every worker writes its rows to `<idx>.rows` and its verdict to `<idx>.meta`
# in the run directory, and NOTHING to the pool's stdout: concurrent writers on
# one stream interleave, and an interleaved FAIL row with someone else's
# captured output underneath it is worse than no row at all. The parent prints
# the rows afterwards, in plan order.
#
# `.meta` is written LAST and moved into place, so it exists only if this
# worker reached the end. A worker that is killed (OOM, a guard that takes its
# process group with it, a pool that is torn down) leaves rows and no verdict,
# and the parent turns a MISSING verdict into a FAILURE -- fail-closed. The
# one thing a run-all dispatcher may never do is drop a guard quietly.
# A PASS ROW IS NOT A VERDICT WHEN THE GUARD SAID "NOT MEASURED" (#3651).
# A passing guard's output was dropped: only its label reached the log. Twelve
# guards exit 0 on UNMEASURED by design (a runner without the tool must not red
# every PR), so `PASS  <guard> [run]` meant either "measured and passed" or "not
# measured here", and the log could not say which -- main run 35561048727 showed
# check_fleet_pv_shapes_advisory.sh as a bare PASS on gx10-build, and #3567's
# criterion (the verdict measured inside a runner) was unobservable anywhere.
#
# So under a PASS row, every captured line whose FIRST token is UNMEASURED or
# SUMMARY is surfaced, indented `      ~ `. UNMEASURED needs no opt-in: a guard
# that says it did not measure is heard whether or not it meant to be. SUMMARY
# is how a guard puts its measured row (runner, tool, version, verdict, corpus)
# into the log. The word anywhere else on a line is not a marker. Capped at 5
# lines plus a count, so a chatty guard cannot bury the rows around it.
surface_pass_summary() { # surface_pass_summary <capture-file>
    awk '
        /^(UNMEASURED|SUMMARY)([[:space:]]|$)/ {
            n++
            if (n <= 5) printf "      ~ %s\n", $0
        }
        END { if (n > 5) printf "      ~ (+%d more UNMEASURED/SUMMARY line(s))\n", n - 5 }
    ' "$1"
}

worker_run_one() {
    spec="$1"
    w_idx="${spec%%:*}"
    w_guard="${spec#*:}"
    w_rows="$GUARD_TREE_RUN_DIR/$w_idx.rows"
    w_meta="$GUARD_TREE_RUN_DIR/$w_idx.meta"
    w_cap="$GUARD_TREE_RUN_DIR/$w_idx.cap"
    w_labels="$GUARD_TREE_RUN_DIR/$w_idx.labels"
    : > "$w_rows"
    : > "$w_labels"
    w_total=0
    w_failed=0
    w_start=$SECONDS

    # Same row shape, same capture-and-indent, as the serial runner it
    # replaces -- only the destination changed.
    worker_row() {
        label="$1"
        shift
        w_total=$((w_total + 1))
        # What is running, for the heartbeat; removed when the check returns.
        w_t0=$SECONDS
        printf '%s\n' "$label" > "$GUARD_TREE_RUN_DIR/$w_idx.running"
        # -k: a guard that ignores TERM is KILLed 30 s later. GNU timeout
        # signals the guard's whole process group, so its children go too.
        timeout -k 30 "$GUARD_TREE_GUARD_TIMEOUT" "$@" >"$w_cap" 2>&1
        w_rc=$?
        rm -f "${GUARD_TREE_RUN_DIR:?}/${w_idx:?}.running"
        if [ "$w_rc" -eq 0 ]; then
            printf 'PASS  %s\n' "$label" >> "$w_rows"
            surface_pass_summary "$w_cap" >> "$w_rows"
        else
            w_failed=$((w_failed + 1))
            printf 'FAIL  %s\n' "$label" >> "$w_rows"
            if { [ "$w_rc" -eq 124 ] || [ "$w_rc" -eq 137 ]; } && [ $((SECONDS - w_t0)) -ge "$GUARD_TREE_GUARD_TIMEOUT" ]; then
                printf '      | guard_tree: TIMEOUT -- %s was still running after %ss (GUARD_TREE_GUARD_TIMEOUT) and was killed; its output so far:\n' \
                    "$label" "$GUARD_TREE_GUARD_TIMEOUT" >> "$w_rows"
                printf 'guard_tree: TIMEOUT %s after %ss -- killed\n' "$label" "$GUARD_TREE_GUARD_TIMEOUT" >&2
            fi
            sed 's/^/      | /' "$w_cap" >> "$w_rows"
            printf '%s\n' "$label" >> "$w_labels"
        fi
    }

    advertises_self_test "$w_guard"
    probe_rc=$?
    if [ "$probe_rc" -eq 0 ]; then
        worker_row "$w_guard [self-test]" bash "$w_guard" --self-test
        worker_row "$w_guard [run]" bash "$w_guard"
    elif [ "$probe_rc" -eq 124 ]; then
        # P-05 (#8467): a --help probe timeout is a failure, not a silent fallback
        w_total=$((w_total + 1))
        w_failed=$((w_failed + 1))
        printf 'FAIL  %s [help-probe]\n' "$w_guard" >> "$w_rows"
        printf '%s [help-probe]\n' "$w_guard" >> "$w_labels"
        worker_row "$w_guard [run]" bash "$w_guard"
    else
        worker_row "$w_guard [run]" bash "$w_guard"
    fi
    rm -f "$w_cap"
    printf 'total=%d\nfailed=%d\nsecs=%d\n' "$w_total" "$w_failed" "$((SECONDS - w_start))" > "$w_meta.tmp"
    mv -f "$w_meta.tmp" "$w_meta"
    return 0
}

if [ -n "$run_one_spec" ]; then
    if [ -z "${GUARD_TREE_RUN_DIR:-}" ] || [ ! -d "${GUARD_TREE_RUN_DIR:-}" ]; then
        printf '%s: --internal-run-one needs GUARD_TREE_RUN_DIR\n' "$0" >&2
        exit 2
    fi
    worker_run_one "$run_one_spec"
    exit 0
fi

# ---------------------------------------------------------------------------
# ORACLE 1 -- how the workflows themselves invoke each guard.
#
# One awk pass over .github/workflows/*.yml emits one row per INVOCATION:
#
#     <basename>\t(ARG|BARE)\t<workflow file>
#
# ARG means the invocation carried an argument, or sat in a step that declares
# an `env:` block (pr-review-quorum.yml passes PR_NUMBER that way, with no
# argument at all -- an env-only invocation is still an invocation this runner
# cannot reproduce). BARE means neither.
#
# MENTION IS NOT INVOCATION, and this is the same distinction
# check_guards_are_wired.sh had to learn the hard way: `sed 's/#.*$//'` strips
# from the FIRST `#`, so a trailing comment cannot mint a fake invocation, and
# the token must sit in command position -- at line start or after
# whitespace/`;`/`&`/`|`/`(`, optionally behind `bash `, `sh ` or `./`.
#
# A trailing `\` (line continuation) and a leading redirect/pipe/terminator in
# the remainder are NOT arguments and are stripped before the emptiness test.
# Reading `bash scripts/check_x.sh >/dev/null` as "takes arguments" would skip
# a guard that runs perfectly well bare, which is coverage lost silently.
#
# #4433: ci.yml's job bodies moved verbatim to ci/sections.yml and run as
# sections of ci.yml's fat jobs, so an invocation there IS a ci.yml invocation
# and is labelled ci.yml. Reading only .github/workflows/*.yml after the move
# turned 7 ARG-only guards into bare runs and hid one behind wired-elsewhere.
workflow_invocations() {
    [ -d .github/workflows ] || return 0
    # An explicit list: an unmatched glob would hand awk a literal `*.yml`,
    # and gawk then reads none of the files, sections.yml included.
    local files=() f
    for f in .github/workflows/*.yml ci/sections.yml; do
        [ ! -f "$f" ] || files+=("$f")
    done
    [ "${#files[@]}" -gt 0 ] || return 0
    awk '
        BEGIN { q = sprintf("%c", 39) }
        FNR == 1 {
            step_env = 0
            cur_job = ""
            nf = split(FILENAME, fp, "/")
            wf = fp[nf]
            base_wf = wf
            if (FILENAME ~ /(^|\/)ci\/sections\.yml$/) { wf = "ci.yml"; base_wf = "ci.yml" }
            re = "(^|[[:space:];&|(])((ba)?sh[[:space:]]+|\\./)?[^[:space:]\"" q "`]*check_[A-Za-z0-9_.-]+\\.sh"
        }
        base_wf == "ci.yml" && /^  [A-Za-z0-9_-]+:[[:space:]]*(#.*)?$/ {
            cur_job = $1
            sub(/:.*/, "", cur_job)
            if (cur_job == "book-build") wf = "ci.yml(book-build)"
            else wf = "ci.yml"
        }
        /^[[:space:]]*-[[:space:]]+(name|run|uses|if|shell|env|with|id):/ { step_env = 0 }
        /^[[:space:]]+env:[[:space:]]*$/ { step_env = 1 }
        {
            line = $0
            sub(/#.*$/, "", line)
            s = line
            while (match(s, re)) {
                tok = substr(s, RSTART, RLENGTH)
                rest = substr(s, RSTART + RLENGTH)
                s = rest
                w = tok
                sub(/^[[:space:];&|(]+/, "", w)
                sub(/^(ba)?sh[[:space:]]+/, "", w)
                sub(/^\.\//, "", w)
                np = split(w, pp, "/")
                base = pp[np]
                sub("^[\"" q "]", "", rest)
                sub(/[[:space:]]+$/, "", rest)
                sub(/\\$/, "", rest)
                sub(/^[[:space:]]+/, "", rest)
                if (rest ~ /^([|;&)>]|2>)/) { rest = "" }
                if (rest != "" || step_env == 1)
                    printf "%s\tARG\t%s\n", base, wf
                else
                    printf "%s\tBARE\t%s\n", base, wf
            }
        }
    ' "${files[@]}" 2>/dev/null
}

INVOCATIONS="$(workflow_invocations)"

# arg_wired_in BASE -- the workflow that wires BASE with arguments/env, when
# EVERY invocation of BASE does. Prints nothing when BASE has a bare
# invocation somewhere, or no invocation at all (an unwired guard is exactly
# what this runner exists to reach).
arg_wired_in() {
    base="$1"
    n_bare="$(awk -F'\t' -v b="$base" '$1 == b && $2 == "BARE"' <<<"$INVOCATIONS" | grep -c .)"
    n_arg="$(awk -F'\t' -v b="$base" '$1 == b && $2 == "ARG"' <<<"$INVOCATIONS" | grep -c .)"
    [ "${n_arg:-0}" -gt 0 ] || return 0
    [ "${n_bare:-0}" -eq 0 ] || return 0
    awk -F'\t' -v b="$base" '$1 == b && $2 == "ARG" { print $3; exit }' <<<"$INVOCATIONS"
}

# wired_elsewhere_in BASE -- the (other) workflow that bare-invokes BASE, when
# ci.yml itself never invokes BASE at all (bare or ARG).
#
# THIS RUNNER IS A STEP INSIDE ci.yml, AND ci.yml IS NOT THE ONLY WORKFLOW.
# book.yml bare-invokes check_book_cli_parity.sh at line 94, after building
# `apr` -- a binary this dispatcher's `--no-cargo` step has no reason to have
# on a bare runner, and ci.yml never names the guard at all. Running it here
# duplicates a guard another workflow already owns and fails it for a reason
# that workflow was written to prevent (no `apr` on PATH). The guard is not
# unwired -- book.yml's own step wires it -- it is wired by a DIFFERENT
# workflow than the one this dispatcher runs inside.
#
# Prints nothing when BASE is invoked in ci.yml at all (bare or ARG -- a
# guard ci.yml also names for itself still runs here), or has no BARE
# invocation anywhere (a guard with only ARG invocations is already the
# arg-wired case above; a guard with no invocation at all is the dark case,
# and BSE-01's intent is that dark guards still run).
wired_elsewhere_in() {
    base="$1"
    n_ci="$(awk -F'\t' -v b="$base" '$1 == b && $3 == "ci.yml"' <<<"$INVOCATIONS" | grep -c .)"
    [ "${n_ci:-0}" -eq 0 ] || return 0
    awk -F'\t' -v b="$base" '$1 == b && $2 == "BARE" { print $3; exit }' <<<"$INVOCATIONS"
}

# ---------------------------------------------------------------------------
# ORACLE 2 -- the release-time registry, read from the guard that owns it.
#
# Absent script => empty registry, which is not a silent hole: this runner then
# RUNS those guards, and check_no_timing_in_required.sh is the thing that turns
# red about it. The two halves cannot both go quiet.
RELEASE_TIME_GUARDS=""
if [ -f scripts/check_no_timing_in_required.sh ]; then
    RELEASE_TIME_GUARDS="$(bash scripts/check_no_timing_in_required.sh --list 2>/dev/null)" \
        || RELEASE_TIME_GUARDS=""
fi

is_release_time() {
    base="$1"
    flat=" $(tr '\n' ' ' <<<"$RELEASE_TIME_GUARDS") "
    case "$flat" in
        *" $base "*) return 0 ;;
    esac
    return 1
}

# ---------------------------------------------------------------------------
# ORACLE 3 -- the shrink-only unwired-guards ledger, read from the guard that
# owns it (PMAT-1062).
#
# scripts/unwired_guards_baseline.txt is check_guards_are_wired.sh's own
# accepted-exemption list: a guard named there is ALREADY KNOWN to be reached
# by no workflow, and that file's ratchet (baseline_ratchet_check, compared
# against merge-base(HEAD, origin/main)) is what forbids the list from
# growing -- so a name can only be here because it was already argued about
# and accepted, never because someone wanted a red guard to stop failing.
# Measured on this branch: all three currently ledgered guards exit non-zero
# run bare (check_book_examples_executable.sh, check_mcp_never_path_resolves_apr.sh,
# check_multiplatform_dogfood.sh) -- a run-all dispatcher running them here
# turns three ALREADY-ACCEPTED gaps into three fresh required-check failures,
# which is not what accepting the gap meant.
#
# Absent file => empty ledger, which is not a silent hole: this runner then
# RUNS those guards, and check_guards_are_wired.sh is the thing whose ratchet
# turns red about a guard that is unwired and unledgered.
UNWIRED_BASELINE_GUARDS=""
if [ -f scripts/unwired_guards_baseline.txt ]; then
    UNWIRED_BASELINE_GUARDS="$(grep -vE '^[[:space:]]*(#|$)' scripts/unwired_guards_baseline.txt 2>/dev/null)" \
        || UNWIRED_BASELINE_GUARDS=""
fi

is_unwired_baseline() {
    base="$1"
    flat=" $(tr '\n' ' ' <<<"$UNWIRED_BASELINE_GUARDS") "
    case "$flat" in
        *" $base "*) return 0 ;;
    esac
    return 1
}

# skip_reason GUARD -- why this runner must not run GUARD bare, or empty.
skip_reason() {
    base="$(basename "$1")"
    if is_release_time "$base"; then
        printf 'release-time (check_no_timing_in_required)\n'
        return 0
    fi
    if is_unwired_baseline "$base"; then
        printf 'unwired-baseline (shrink-only ledger)\n'
        return 0
    fi
    wf="$(arg_wired_in "$base")"
    if [ -n "$wf" ]; then
        printf 'wired-with-args in %s\n' "$wf"
        return 0
    fi
    wf="$(wired_elsewhere_in "$base")"
    if [ -n "$wf" ]; then
        printf 'wired-elsewhere %s\n' "$wf"
    fi
}

# advertises_self_test and the worker are defined above, beside the
# --internal-run-one dispatch they belong to.

# #4108 (gemini review, lane 1) -- THE UNIVERSE ITSELF must be whole before it is
# planned, and before --dry-run answers too: check_guards_are_wired.sh reads the
# dry-run, so a guard missing there would be invisible to the wiring meta-guard (ph4). A guard tracked in git but missing from disk is dropped SILENTLY by both
# `grep -L` (no-cargo) and `grep -l` (cargo-only): it lands in neither universe, is
# never planned, and the planned/accounted check below cannot see what was never
# planned. So every tracked guard must exist, and a failed listing is fatal.
if ! tracked="$(git ls-files 'scripts/check_*.sh')"; then
    printf 'FAIL  guard_tree [universe]\n'
    printf '      | guard_tree: git ls-files failed -- the guard universe is unknown, so no run is a verdict.\n'
    printf '0 checks, 1 failed\n'
    exit 1
fi
missing=""
while IFS= read -r g; do
    # present AND readable: grep -L/-l skips an unreadable file exactly as it skips a
    # missing one (ph5 lane 1), so both are refused here, before any subset is computed
    [ -n "$g" ] && { [ ! -f "$g" ] || [ ! -r "$g" ]; } && missing="${missing}${g} "
done <<<"$tracked"
if [ -n "$missing" ]; then
    printf 'FAIL  guard_tree [universe]\n'
    printf '      | guard_tree: tracked guard(s) missing from disk or unreadable: %s-- they would be dropped from every universe unseen.\n' "$missing"
    printf '0 checks, 1 failed\n'
    exit 1
fi

guards="$(universe_for_subset)"
# #4108 (ph9 review, gemini lane) -- the subset's own listing can come back SHORT with nothing
# to say so: `grep -L`/`grep -l` report a file they failed to read on stderr and their exit
# status tracks the match, not the listing (why `|| exit 1` was declined), and the
# planned/accounted check below cannot see a guard that was never listed. The two cargo
# subsets PARTITION the tracked universe, so their sizes must sum to it: a guard lost by
# either listing is a count short, whichever subset this run asked for.
if [ "$subset" != all ]; then
    n_tracked=$(grep -c . <<<"$tracked")
    n_free=$(cargo_free_universe | grep -c .)
    n_only=$(cargo_only_universe | grep -c .)
    if [ $((n_free + n_only)) -ne "$n_tracked" ]; then
        printf 'FAIL  guard_tree [universe]\n'
        printf '      | guard_tree: %d tracked guard(s), but the cargo-free (%d) and cargo-only (%d) listings cover %d -- a guard was lost from a subset, so no run is a verdict.\n' \
            "$n_tracked" "$n_free" "$n_only" "$((n_free + n_only))"
        printf '0 checks, 1 failed\n'
        exit 1
    fi
fi

RUN_DIR="$(mktemp -d)" || exit 1
trap 'rm -rf "${RUN_DIR:?}"' EXIT

total=0
failed=0
fail_rows=""
skipped=0
to_run=0

# ---------------------------------------------------------------------------
# 1. THE PLAN -- built serially, in universe order, and it is what fixes the
#    ORDER OF THE OUTPUT. The pool below finishes in whatever order the host
#    decides; nothing downstream ever learns that order.
#
#    One line per guard: `SKIP<TAB><guard><TAB><reason>` or `RUN<TAB><guard>`.
#    skip_reason reads three oracles and costs nothing worth parallelising.
PLAN="$RUN_DIR/plan"
: > "$PLAN"
# #4108: the plan is COUNTED IN MEMORY as it is written, because the file is not
# the witness of itself. On lambda the scratch dir vanished mid-run, the tally
# loop below read nothing from a missing $PLAN, and the run printed
# "0 checks, 0 failed" and exited 0 -- `make gate` green on nothing.
planned=0
while IFS= read -r g; do
    [ -n "$g" ] || continue
    planned=$((planned + 1))
    reason="$(skip_reason "$g")"
    if [ -n "$reason" ]; then
        printf 'SKIP\t%s\t%s\n' "$g" "$reason" >> "$PLAN"
    else
        printf 'RUN\t%s\t\n' "$g" >> "$PLAN"
    fi
done <<<"$guards"

TAB="$(printf '\t')"

if [ "$dry_run" -eq 1 ]; then
    while IFS="$TAB" read -r kind g reason; do
        case "$kind" in
            SKIP) skipped=$((skipped + 1)); printf 'skipped: %s -- %s\n' "$g" "$reason" ;;
            RUN)  to_run=$((to_run + 1));   printf 'run: %s\n' "$g" ;;
        esac
    done < "$PLAN"
    printf '%d to run, %d skipped\n' "$to_run" "$skipped"
    # #4108 (ph5 lane 1): the dry-run answers for the whole plan or not at all -- a plan
    # file lost before it was read back prints fewer rows, and the wiring meta-guard
    # reads exactly these rows.
    if [ $((to_run + skipped)) -ne "$planned" ]; then
        printf 'FAIL  guard_tree [plan] -- the plan held %d guard(s) and the dry-run recovered %d\n' "$planned" "$((to_run + skipped))" >&2
        exit 1
    fi
    # #4108 (ph9 review, sonnet lane): the dry-run's own vacuity check -- the run path fails
    # "0 checks executed" below, and a dry-run that planned nothing answers nothing either.
    if [ "$planned" -eq 0 ]; then
        printf 'FAIL  guard_tree [vacuous] -- the dry-run planned 0 guard(s); an empty plan is not a dispatch list\n' >&2
        exit 1
    fi
    exit 0
fi

# ---------------------------------------------------------------------------
# 2. THE POOL. `<index>:<guard>` per line, one worker per line, -P at a time.
#    The index is the guard's LINE NUMBER IN THE PLAN, so a worker's files are
#    addressable by the parent without any communication back from the pool.
WORKLIST="$RUN_DIR/worklist"
SERIAL_LIST="$RUN_DIR/serial"
: > "$WORKLIST"
: > "$SERIAL_LIST"
idx=0
while IFS="$TAB" read -r kind g reason; do
    idx=$((idx + 1))
    [ "$kind" = RUN ] || continue
    # THE SERIAL LANE (#4046). A guard carrying the line `# guard-tree: serial` asserts
    # wall-clock windows (a server must be ready within N s) that do not hold while seven
    # other guards share the CPU; on CI's clean-room runners check_ladder_serve_teardown
    # failed only under the pool. It runs AFTER the pool, one at a time, so nothing overlaps it.
    # This does not change what the guard asserts, only what runs beside it.
    if grep -qx '# guard-tree: serial' "$g" 2>/dev/null; then
        printf '%d:%s\n' "$idx" "$g" >> "$SERIAL_LIST"
    else
        printf '%d:%s\n' "$idx" "$g" >> "$WORKLIST"
    fi
done < "$PLAN"

# LONGEST FIRST. The pool ends with its last guard, so a long one that starts late makes everything wait.
# ci/guard-costs.tsv holds measured seconds and the pool takes the guards in that order, one without a row
# as 30 s. Only the START order moves; the output keeps the plan's. A wrong or old row costs time only.
GUARD_COSTS=ci/guard-costs.tsv
if [ -f "$GUARD_COSTS" ]; then
    if awk -F'\t' '
        FILENAME == ARGV[1] { if ($0 ~ /^[ \t]*(#|$)/) next
                              if (NF != 2 || $2 !~ /^[0-9]+$/) exit 1
                              secs[$1] = $2; next }
        { g = $0; sub(/^[0-9]+:/, "", g); printf "%d\t%d\t%s\n", (g in secs) ? secs[g] : 30, FNR, $0 }
    ' "$GUARD_COSTS" "$WORKLIST" > "$RUN_DIR/costed"; then
        sort -t "$TAB" -k1,1nr -k2,2n "$RUN_DIR/costed" | cut -f3- > "$RUN_DIR/ordered"
        # the reordered list must hold the plan's guards and no other: a guard lost here would not run
        if [ "$(LC_ALL=C sort "$RUN_DIR/ordered")" != "$(LC_ALL=C sort "$WORKLIST")" ]; then
            printf 'FAIL  guard_tree [order]\n'
            printf '      | guard_tree: the longest-first list does not hold the guards of the plan -- no run is a verdict.\n'
            printf '0 checks, 1 failed\n'
            exit 1
        fi
        cp "$RUN_DIR/ordered" "$WORKLIST"
    else
        printf 'guard_tree: %s is broken (a row is not PATH<TAB>SECONDS) -- running in the order of names\n' "$GUARD_COSTS" >&2
    fi
fi

# THE HEARTBEAT (row 25): names every check still running, every
# GUARD_TREE_HEARTBEAT seconds, live on stderr. It stops when the `done` file
# appears and is waited for, never signalled: a forked subshell TERMed early
# would run this script's EXIT trap and remove $RUN_DIR under the pool.
# It also stops when $RUN_DIR is gone or this script is (#4108's lost scratch
# dir): with no `done` file possible it would otherwise loop forever and hold
# the caller's captured stdout open.
(
    trap - EXIT
    parent=$$
    last=$SECONDS
    # Ages are counted from when this loop first saw a check's .running file
    # (scanned every second), on this shell's own SECONDS clock: no wall-clock
    # read (bashrs DET002), and a worker is a separate xargs process whose
    # SECONDS is not ours. A label change on the same file restarts its age.
    declare -A seen_t0=() seen_lbl=()
    while [ ! -e "$RUN_DIR/done" ] && [ -d "$RUN_DIR" ] && kill -0 "$parent" 2>/dev/null; do
        sleep 1
        due=0
        [ $((SECONDS - last)) -lt "$GUARD_TREE_HEARTBEAT" ] || { due=1; last=$SECONDS; }
        for f in "$RUN_DIR"/*.running; do
            [ -f "$f" ] || continue
            IFS= read -r lbl < "$f" 2>/dev/null || continue
            [ -n "$lbl" ] || continue
            if [ "${seen_lbl[$f]-}" != "$lbl" ]; then
                seen_lbl[$f]=$lbl
                seen_t0[$f]=$SECONDS
            fi
            [ "$due" -eq 1 ] || continue
            printf 'guard_tree: still running: %s (%ss)\n' "$lbl" "$((SECONDS - ${seen_t0[$f]}))" >&2
        done
    done
) &
heartbeat_pid=$!

if [ -s "$WORKLIST" ]; then
    # `-I{}` makes xargs split on newlines only (a guard path never contains
    # one) and pass exactly one spec per process. The pool's own exit status is
    # deliberately NOT the verdict: a worker exits 0 whatever its guard did,
    # and a worker that did not exit at all is judged by its missing .meta
    # below. Reading a verdict off xargs would make "an argument failed" and
    # "a guard failed" the same sentence.
    GUARD_TREE_RUN_DIR="$RUN_DIR" xargs -a "$WORKLIST" -r -I{} -P "$GUARD_TREE_JOBS" \
        bash "$SELF" "--internal-run-one={}" || true
fi
while IFS= read -r spec; do
    [ -n "$spec" ] || continue
    GUARD_TREE_RUN_DIR="$RUN_DIR" bash "$SELF" "--internal-run-one=$spec" || true
done < "$SERIAL_LIST"
: > "$RUN_DIR/done"
wait "$heartbeat_pid" 2>/dev/null || true

# ---------------------------------------------------------------------------
# 3. THE OUTPUT -- plan order, one guard's rows at a time, never interleaved.
idx=0
accounted=0
while IFS="$TAB" read -r kind g reason; do
    idx=$((idx + 1))
    accounted=$((accounted + 1))
    if [ "$kind" = SKIP ]; then
        skipped=$((skipped + 1))
        printf 'skipped: %s -- %s\n' "$g" "$reason"
        continue
    fi
    rows="$RUN_DIR/$idx.rows"
    meta="$RUN_DIR/$idx.meta"
    g_total=""
    g_failed=""
    if [ -f "$meta" ]; then
        g_total="$(sed -n 's/^total=//p' "$meta" | head -1)"
        g_failed="$(sed -n 's/^failed=//p' "$meta" | head -1)"
    fi
    case "${g_total:-}" in ''|*[!0-9]*) g_total="" ;; esac
    case "${g_failed:-}" in ''|*[!0-9]*) g_failed="" ;; esac
    if [ -z "$g_total" ] || [ -z "$g_failed" ]; then
        # FAIL-CLOSED. No verdict means this guard did not run to completion,
        # and a guard that cannot run is a FAILURE -- never a skip, never a
        # row that quietly is not there. (A dispatcher that counted only the
        # verdicts it found would report "N-1 checks, 0 failed" and go green.)
        total=$((total + 1))
        failed=$((failed + 1))
        printf 'FAIL  %s [run]\n' "$g"
        printf '      | guard_tree: no verdict was written for this guard -- its worker did not finish.\n'
        [ -s "$rows" ] && sed 's/^/      | /' "$rows"
        fail_rows="${fail_rows}${g} [run]
"
        continue
    fi
    [ -f "$rows" ] && cat "$rows"
    total=$((total + g_total))
    # ONE INCREMENT PER FAILING CHECK, and deliberately not `failed + g_failed`.
    # scripts/tests/guard_tree_test.sh proves this runner is not fail-fast by
    # MUTATING it into a fail-fast one -- `sed 's/failed=$((failed + 1))/&; exit
    # 1/'` -- and then demanding the mutant miss the second failing guard. A
    # summed accumulator has no such seam, so the mutation would stop
    # discriminating and that row would go green for a runner nobody proved
    # anything about. The seam is load-bearing; keep the shape.
    n_left="$g_failed"
    while [ "$n_left" -gt 0 ]; do
        failed=$((failed + 1))
        n_left=$((n_left - 1))
    done
    if [ -s "$RUN_DIR/$idx.labels" ]; then
        while IFS= read -r lbl; do
            [ -n "$lbl" ] || continue
            fail_rows="${fail_rows}${lbl}
"
        done < "$RUN_DIR/$idx.labels"
    fi
done < "$PLAN"

# #4108 -- VACUITY IS A FAILURE. Two independent witnesses, both fail-closed:
#   (a) every guard the plan held was accounted for by the tally above -- a
#       lost or truncated $PLAN reads as FEWER, never as a clean run;
#   (b) at least one check executed -- "0 checks, 0 failed" answers nothing,
#       whatever the cause (lost plan, empty universe, everything skipped).
if [ "$accounted" -ne "$planned" ]; then
    failed=$((failed + 1))
    printf 'FAIL  guard_tree [plan]\n'
    printf '      | guard_tree: the plan held %d guard(s) and %d were accounted for -- its scratch dir (%s) was lost or truncated mid-run, so this run has no verdict.\n' \
        "$planned" "$accounted" "$RUN_DIR"
    fail_rows="${fail_rows}guard_tree [plan]
"
fi
if [ "$total" -eq 0 ]; then
    failed=$((failed + 1))
    printf 'FAIL  guard_tree [vacuous]\n'
    printf '      | guard_tree: 0 checks executed (%d planned, %d skipped) -- a run that executed nothing is not a pass.\n' \
        "$planned" "$skipped"
    fail_rows="${fail_rows}guard_tree [vacuous]
"
fi

printf 'dispatch: up to %d guard(s) at a time (GUARD_TREE_JOBS)\n' "$GUARD_TREE_JOBS"
# WHERE THE WALL CLOCK WENT. The pool's wall time is set by its slowest guards,
# and without this line a slow guard-tree is a single opaque number (#4429's
# x86-main: 1409 s for this one step, and no way to say which guard spent it).
idx=0
while IFS="$TAB" read -r kind g reason; do
    idx=$((idx + 1))
    [ "$kind" = RUN ] || continue
    s="$(sed -n 's/^secs=//p' "$RUN_DIR/$idx.meta" 2>/dev/null | head -1)"
    case "${s:-}" in ''|*[!0-9]*) continue ;; esac
    printf '%d\t%s\n' "$s" "$g"
done < "$PLAN" | sort -rn | head -n "${GUARD_TREE_SLOWEST:-15}" | while IFS="$TAB" read -r s g; do
    printf 'slowest: %5ds  %s\n' "$s" "$g"
done
printf '%d guard(s) skipped\n' "$skipped"
printf '%d checks, %d failed\n' "$total" "$failed"
if [ "$failed" -gt 0 ]; then
    printf 'FAILED:\n%s' "$fail_rows" >&2
    exit 1
fi
exit 0
