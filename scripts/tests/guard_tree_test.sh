#!/usr/bin/env bash
#
# guard_tree_test.sh -- acceptance test for scripts/guard_tree.sh (BSE-01,
# PMAT-1062).
#
# Asserts:
#   1. guard_tree.sh runs EVERY guard in a fixture and reports EVERY
#      failure, not just the first (no fail-fast), exiting 1.
#   2. A fail-fast MUTANT of guard_tree.sh (stops at the first failure, the
#      exact regression this script exists to catch) is shown to go RED
#      against the very same fixture and assertion -- proving check #1
#      actually discriminates rather than passing by construction.
#   3. `--list` equals `git ls-files 'scripts/check_*.sh'` over the real
#      repo.
#   4. `--list --no-cargo` has the same count as
#      `git ls-files 'scripts/check_*.sh' | grep -LE '(^|[^a-z_-])cargo '`.
#   5. The summary line reads `N checks, M failed`.
#   8. `--dry-run` DECIDES and executes nothing: over a fixture holding two
#      guards that exit 1 it must exit 0 and print no FAIL row.
#   9. The release-time skip is read from `check_no_timing_in_required.sh
#      --list` and ONLY from there -- planting a stub registry skips a guard,
#      removing it runs the guard again (the control).
#  10. The argument/env skip is read from the workflows -- an invocation with
#      an argument skips, a BARE invocation of the same guard does not.
#  11. Over the real repo, `--no-cargo --dry-run` skips guards for BOTH
#      reasons, because the two come from two oracles and either can go empty.
#  12. `check_guards_are_wired.sh` counts a dispatched guard as wired, and a
#      mutant whose dispatcher_wired() returns nothing -- the pre-BSE-01
#      behaviour that reported 29 CI-run guards as dark -- fails its own case
#      table.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
GUARD_TREE="$REPO_ROOT/scripts/guard_tree.sh"

total=0
failed=0

pass_row() {
    total=$((total + 1))
    printf 'PASS  %s\n' "$1"
}

fail_row() {
    total=$((total + 1))
    failed=$((failed + 1))
    printf 'FAIL  %s\n' "$1"
    [ -n "${2:-}" ] && printf '      | %s\n' "$2"
}

cleanup_dirs=""
on_exit() {
    for d in $cleanup_dirs; do
        rm -rf "${d:?on_exit: refusing to rm -rf an empty path}"
    done
}
trap on_exit EXIT

# ---------------------------------------------------------------------------
# Fixture: a throwaway git repo carrying a real copy of guard_tree.sh plus
# one passing and two deliberately failing check_*.sh guards.
# ---------------------------------------------------------------------------
make_fixture() {
    dir="$(mktemp -d)" || exit 1
    # An EMPTY template dir: `git init` otherwise inherits this machine's global
    # template hooks, and a pre-commit hook that fails would leave the fixture
    # with no commit at all -- `git ls-files` then answers nothing and every row
    # below passes over an empty universe.
    mkdir -p "$dir/.empty-git-template"
    git -C "$dir" init -q --template="$dir/.empty-git-template"
    git -C "$dir" config user.email test@example.invalid
    git -C "$dir" config user.name "guard_tree_test"
    mkdir -p "$dir/scripts"
    cp "$GUARD_TREE" "$dir/scripts/guard_tree.sh"
    chmod +x "$dir/scripts/guard_tree.sh"

    cat >"$dir/scripts/check_good.sh" <<'SH'
#!/usr/bin/env bash
exit 0
SH

    cat >"$dir/scripts/check_fail_alpha.sh" <<'SH'
#!/usr/bin/env bash
echo "check_fail_alpha: deliberately red"
exit 1
SH

    cat >"$dir/scripts/check_fail_beta.sh" <<'SH'
#!/usr/bin/env bash
echo "check_fail_beta: deliberately red"
exit 1
SH

    chmod +x "$dir"/scripts/check_*.sh

    # A guard WITHOUT the executable bit. Ten of the 96 tracked guards are
    # mode 100644 (git ls-files -s 'scripts/check_*.sh'), and ci.yml has
    # always invoked every guard as `bash scripts/check_X.sh`, so the mode
    # never mattered there. A runner that execs the path directly turns those
    # ten into "Permission denied" FAIL rows -- a red row for a guard that
    # was never run, which is the one thing a run-all runner may not do.
    # Created AFTER the blanket chmod above so the mode is the assertion.
    cat >"$dir/scripts/check_noexec.sh" <<'SH'
#!/usr/bin/env bash
echo "check_noexec: passes, and carries no executable bit"
exit 0
SH
    chmod 644 "$dir/scripts/check_noexec.sh"

    git -C "$dir" add -A
    git -C "$dir" -c commit.gpgsign=false commit -q -m fixture
    printf '%s\n' "$dir"
}

# make_fail_fast_mutant SRC DST -- rewrite guard_tree.sh so it exits on the
# FIRST failed guard instead of collecting every result. This is the exact
# shape of the bug guard_tree.sh exists to fix (GitHub Actions steps stopping
# at the first red step), reintroduced deliberately so we can prove the
# assertion above would have caught it.
make_fail_fast_mutant() {
    src="$1"
    dst="$2"
    sed 's/failed=\$((failed + 1))/failed=$((failed + 1)); exit 1/' "$src" >"$dst"
    chmod +x "$dst"
}

# ---------------------------------------------------------------------------
# 1. Run-all / report-all, against the real guard_tree.sh.
# ---------------------------------------------------------------------------
fixture="$(make_fixture)"
cleanup_dirs="$cleanup_dirs $fixture"

out="$(cd "$fixture" && bash scripts/guard_tree.sh 2>&1)"
rc=$?
n_alpha="$(grep -c 'check_fail_alpha.sh' <<<"$out")"
n_beta="$(grep -c 'check_fail_beta.sh' <<<"$out")"

if [ "$rc" -eq 1 ] && [ "${n_alpha:-0}" -gt 0 ] && [ "${n_beta:-0}" -gt 0 ]; then
    pass_row "runs every guard and reports every failure (both names present, exit 1)"
else
    fail_row "runs every guard and reports every failure" \
        "rc=$rc n_alpha=${n_alpha:-0} n_beta=${n_beta:-0}"
fi

# ---------------------------------------------------------------------------
# 1b. A guard without the executable bit must be RUN, not reported FAIL.
#     ci.yml invokes every guard as `bash scripts/check_X.sh`; the runner must
#     use the same form, or the ten mode-644 guards in this repo become red
#     rows nobody executed.
# ---------------------------------------------------------------------------
n_noexec_pass="$(grep -c '^PASS  scripts/check_noexec\.sh \[run\]$' <<<"$out")"
n_noexec_denied="$(grep -c 'check_noexec.*[Pp]ermission denied' <<<"$out")"

if [ "${n_noexec_pass:-0}" -gt 0 ] && [ "${n_noexec_denied:-0}" -eq 0 ]; then
    pass_row "a mode-644 guard is run through bash, not exec'd (PASS row, no EACCES)"
else
    fail_row "a mode-644 guard is run through bash, not exec'd" \
        "pass_rows=${n_noexec_pass:-0} permission_denied=${n_noexec_denied:-0}"
fi

# ---------------------------------------------------------------------------
# 2. The fail-fast mutation must go RED against the SAME fixture and the
#    SAME assertion (poka-yoke: prove #1 actually discriminates).
# ---------------------------------------------------------------------------
mutant="$fixture/scripts/guard_tree_failfast.sh"
make_fail_fast_mutant "$fixture/scripts/guard_tree.sh" "$mutant"

mutant_out="$(cd "$fixture" && bash scripts/guard_tree_failfast.sh 2>&1)"
m_alpha="$(grep -c 'check_fail_alpha.sh' <<<"$mutant_out")"
m_beta="$(grep -c 'check_fail_beta.sh' <<<"$mutant_out")"

# The mutant stops at the FIRST failing guard git ls-files hands back, so it
# can never report BOTH fail_alpha and fail_beta -- if it did, the mutation
# failed to reintroduce fail-fast and this row itself must fail loudly.
if [ "${m_alpha:-0}" -gt 0 ] && [ "${m_beta:-0}" -gt 0 ]; then
    fail_row "fail-fast mutation must go RED (mutation did not discriminate)" \
        "mutant reported both names: m_alpha=${m_alpha:-0} m_beta=${m_beta:-0}"
else
    pass_row "fail-fast mutation goes RED (misses at least one failing guard name)"
fi

# ---------------------------------------------------------------------------
# 3. --list equals git ls-files 'scripts/check_*.sh' over the real repo.
# ---------------------------------------------------------------------------
real_list="$(cd "$REPO_ROOT" && git ls-files 'scripts/check_*.sh' | sort)"
guard_list="$(cd "$REPO_ROOT" && bash scripts/guard_tree.sh --list | sort)"

if [ "$real_list" = "$guard_list" ]; then
    pass_row "--list equals git ls-files 'scripts/check_*.sh'"
else
    fail_row "--list equals git ls-files 'scripts/check_*.sh'" "lists differ"
fi

# ---------------------------------------------------------------------------
# 4. --list --no-cargo count matches the grep -LE count, over the real repo.
# ---------------------------------------------------------------------------
expected_no_cargo="$(cd "$REPO_ROOT" && git ls-files 'scripts/check_*.sh' \
    | xargs -r grep -LE '(^|[^a-z_-])cargo ' | wc -l | tr -d ' ')"
actual_no_cargo="$(cd "$REPO_ROOT" && bash scripts/guard_tree.sh --list --no-cargo \
    | wc -l | tr -d ' ')"

if [ "$expected_no_cargo" = "$actual_no_cargo" ]; then
    pass_row "--no-cargo count matches grep -LE '(^|[^a-z_-])cargo ' ($actual_no_cargo)"
else
    fail_row "--no-cargo count matches grep -LE count" \
        "expected=$expected_no_cargo actual=$actual_no_cargo"
fi

# ---------------------------------------------------------------------------
# 5. Summary line reads "N checks, M failed".
# ---------------------------------------------------------------------------
n_summary="$(grep -cE '^[0-9]+ checks, [0-9]+ failed$' <<<"$out")"
if [ "${n_summary:-0}" -gt 0 ]; then
    pass_row 'summary line reads "N checks, M failed"'
else
    fail_row 'summary line reads "N checks, M failed"' "no matching line in: $out"
fi

# ---------------------------------------------------------------------------
# 6. PMAT-238 (paiml/infra#435): the container CARGO_HOME mount must carry
#    registry/ together with .package-cache and .package-cache-mutate.
#
#    A registry mounted WITHOUT both lock files is infra#77: every container
#    takes a private flock while they all write one shared registry, so the
#    lock serialises nothing and the registry corrupts instead. The two legs
#    below are (a) ci.yml names the three together, and (b) the job that runs
#    the cargo guards contains no `:/usr/local/cargo/registry` mount -- (b) is
#    the discriminating one: restoring the registry-only mount turns it red.
#
#    grep -c over a captured variable throughout. `producer | grep -q`
#    SIGPIPEs the producer under pipefail and can read a real match as a
#    false negative.
# ---------------------------------------------------------------------------
# #4433: the job bodies (step text, mounts, target dirs) live in ci/sections.yml,
# verbatim; ci.yml now holds only the fat jobs that run them as sections.
CI_YML="$REPO_ROOT/ci/sections.yml"
ci_text="$(cat "$CI_YML")"

n_together="$(grep -cE 'registry/.*\.package-cache.*\.package-cache-mutate' <<<"$ci_text")"
if [ "${n_together:-0}" -gt 0 ]; then
    pass_row "ci.yml names registry/, .package-cache and .package-cache-mutate together"
else
    fail_row "ci.yml names registry/, .package-cache and .package-cache-mutate together" \
        "no line names all three (matches=${n_together:-0})"
fi

# The guard-cargo job body: from its key to the next top-level job key.
# guard-cargo AND its guard-cargo-steps manifest (#4415): the docker steps run by
# scripts/ci_guards.sh guard-cargo live in the manifest.
guard_cargo_job="$(awk '/^  guard-cargo-(shard|steps):/{f=1;print;next} f&&/^  [a-z][a-z0-9_-]*:/{f=0} f' <<<"$ci_text")"
n_job="$(grep -c '^    name: guard-cargo-shard' <<<"$guard_cargo_job")"
n_registry_only="$(grep -c -- ':/usr/local/cargo/registry' <<<"$guard_cargo_job")"
n_cargo_home="$(grep -c -- '-e CARGO_HOME=' <<<"$guard_cargo_job")"

if [ "${n_job:-0}" -eq 1 ] && [ "${n_registry_only:-0}" -eq 0 ] && [ "${n_cargo_home:-0}" -gt 0 ]; then
    pass_row "guard-cargo mounts the whole CARGO_HOME, never registry/ alone"
else
    fail_row "guard-cargo mounts the whole CARGO_HOME, never registry/ alone" \
        "job_found=${n_job:-0} registry_only_mounts=${n_registry_only:-0} cargo_home_env=${n_cargo_home:-0}"
fi

# ---------------------------------------------------------------------------
# 7. The two guard jobs must not resolve to one target dir. workspace-test
#    mounts run-<RUN_ID>; guard-cargo must mount run-<RUN_ID>-guards, or the
#    dep-info race (aprender#2822) is back.
# ---------------------------------------------------------------------------
n_suffix="$(grep -c 'run-\${{ github.run_id }}-guards' <<<"$guard_cargo_job")"
if [ "${n_suffix:-0}" -gt 0 ]; then
    pass_row "guard-cargo has its own target dir suffix (run-<RUN_ID>-guards)"
else
    fail_row "guard-cargo has its own target dir suffix (run-<RUN_ID>-guards)" \
        "matches=${n_suffix:-0}"
fi

# ---------------------------------------------------------------------------
# 8. --dry-run decides and executes NOTHING.
#
#    The fixture holds two guards that exit 1. A dry run over it must exit 0
#    and print no FAIL row at all -- that is the only evidence available that
#    nothing ran, and it is exactly the evidence the real run produces the
#    opposite of two rows above.
# ---------------------------------------------------------------------------
dry_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
dry_rc=$?
n_dry_fail="$(grep -c '^FAIL' <<<"$dry_out")"
n_dry_run="$(grep -c '^run: ' <<<"$dry_out")"

if [ "$dry_rc" -eq 0 ] && [ "${n_dry_fail:-0}" -eq 0 ] && [ "${n_dry_run:-0}" -ge 4 ]; then
    pass_row "--dry-run decides without executing (rc=0, no FAIL row, $n_dry_run run: rows)"
else
    fail_row "--dry-run decides without executing" \
        "rc=$dry_rc fail_rows=${n_dry_fail:-0} run_rows=${n_dry_run:-0}"
fi

# ---------------------------------------------------------------------------
# 9. The release-time skip is DERIVED from check_no_timing_in_required.sh
#    --list, not from a list living in guard_tree.sh.
#
#    Planted stub registry naming check_fail_alpha.sh => that guard is skipped
#    and does NOT fail the run. Remove the stub => it is back to a FAIL row.
#    The control is the whole point: a runner that skipped everything would
#    pass the first half on its own.
# ---------------------------------------------------------------------------
cat >"$fixture/scripts/check_no_timing_in_required.sh" <<'SH'
#!/usr/bin/env bash
if [ "${1:-}" = "--list" ]; then
    printf 'check_fail_alpha.sh\n'
    exit 0
fi
exit 0
SH
reg_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_reg_skip="$(grep -c '^skipped: scripts/check_fail_alpha\.sh -- release-time (check_no_timing_in_required)$' <<<"$reg_out")"
rm -f "$fixture/scripts/check_no_timing_in_required.sh"
ctl_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_ctl_run="$(grep -c '^run: scripts/check_fail_alpha\.sh$' <<<"$ctl_out")"

if [ "${n_reg_skip:-0}" -eq 1 ] && [ "${n_ctl_run:-0}" -eq 1 ]; then
    pass_row "release-time skip is read from check_no_timing_in_required.sh --list (and only from it)"
else
    fail_row "release-time skip is read from check_no_timing_in_required.sh --list" \
        "with_registry_skip=${n_reg_skip:-0} without_registry_run=${n_ctl_run:-0}"
fi

# ---------------------------------------------------------------------------
# 10. The argument/env skip is DERIVED from the workflows themselves.
#
#     A guard whose only invocation carries an argument cannot be run bare by
#     this runner (check_beat_measurements.sh <beat-log> is the live case). The
#     control is the same workflow with the argument removed: a BARE invocation
#     must NOT skip it, or the runner would quietly stop running every guard
#     any workflow happens to name.
#
#     The bare control is written to ci.yml (not e.g. nightly.yml): since
#     PMAT-1062 a BARE invocation in a workflow OTHER than ci.yml, with none
#     in ci.yml, is the wired-elsewhere case (rows 13-17 below) and would
#     confound this row. ci.yml naming the guard for itself is neither
#     arg-wired nor wired-elsewhere -- it is the plain "this dispatcher's own
#     workflow also runs it bare" case, which must still run here.
# ---------------------------------------------------------------------------
mkdir -p "$fixture/.github/workflows"
printf 'jobs:\n  n:\n    steps:\n      - run: bash scripts/check_fail_beta.sh "$LOG"\n' \
    >"$fixture/.github/workflows/nightly.yml"
arg_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_arg_skip="$(grep -c '^skipped: scripts/check_fail_beta\.sh -- wired-with-args in nightly\.yml$' <<<"$arg_out")"

rm -f "$fixture/.github/workflows/nightly.yml"
printf 'jobs:\n  n:\n    steps:\n      - run: bash scripts/check_fail_beta.sh\n' \
    >"$fixture/.github/workflows/ci.yml"
bare_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_bare_run="$(grep -c '^run: scripts/check_fail_beta\.sh$' <<<"$bare_out")"
rm -rf "${fixture:?row 10: refusing to rm -rf an empty path}/.github"

if [ "${n_arg_skip:-0}" -eq 1 ] && [ "${n_bare_run:-0}" -eq 1 ]; then
    pass_row "argument-wired skip is derived from the workflows (a BARE invocation still runs)"
else
    fail_row "argument-wired skip is derived from the workflows" \
        "with_arg_skip=${n_arg_skip:-0} bare_run=${n_bare_run:-0}"
fi

# ---------------------------------------------------------------------------
# 10s. #4433: ci/sections.yml invocations are ci.yml invocations.
#
#     ci.yml's job bodies moved verbatim to ci/sections.yml. Read only
#     .github/workflows/, the real tree ran 7 arg-only guards bare and hid one
#     behind wired-elsewhere. (a) an ARG invocation only in sections.yml
#     skips as wired-with-args in ci.yml; (b) a BARE one there alongside a
#     nightly bare one still runs -- it is ci.yml's own, not wired-elsewhere.
# ---------------------------------------------------------------------------
mkdir -p "$fixture/.github/workflows" "$fixture/ci"
printf 'jobs:\n  n:\n    steps:\n      - run: bash scripts/check_fail_beta.sh "$LOG"\n' \
    >"$fixture/ci/sections.yml"
sect_arg_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_sect_arg="$(grep -c '^skipped: scripts/check_fail_beta\.sh -- wired-with-args in ci\.yml$' <<<"$sect_arg_out")"
printf 'jobs:\n  n:\n    steps:\n      - run: bash scripts/check_fail_beta.sh\n' \
    >"$fixture/ci/sections.yml"
cp "$fixture/ci/sections.yml" "$fixture/.github/workflows/nightly.yml"
sect_bare_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_sect_bare="$(grep -c '^run: scripts/check_fail_beta\.sh$' <<<"$sect_bare_out")"
rm -rf "${fixture:?row 10s: refusing to rm -rf an empty path}/.github" "${fixture:?}/ci"

if [ "${n_sect_arg:-0}" -eq 1 ] && [ "${n_sect_bare:-0}" -eq 1 ]; then
    pass_row "ci/sections.yml invocations count as ci.yml's (arg-wired skips; bare still runs)"
else
    fail_row "ci/sections.yml invocations count as ci.yml's" \
        "sections_arg_skip=${n_sect_arg:-0} sections_bare_run=${n_sect_bare:-0}"
fi

# ---------------------------------------------------------------------------
# 11. Over the REAL repo, --no-cargo --dry-run skips both populations.
#
#     A count alone would pass on three skips of one kind; both reasons must
#     appear, because they come from two different oracles and either can go
#     silently empty.
# ---------------------------------------------------------------------------
real_dry="$(cd "$REPO_ROOT" && bash scripts/guard_tree.sh --no-cargo --dry-run 2>&1)"
n_skipped="$(grep -c '^skipped: ' <<<"$real_dry")"
n_release="$(grep -c 'release-time (check_no_timing_in_required)' <<<"$real_dry")"
n_argwired="$(grep -c 'wired-with-args in ' <<<"$real_dry")"

if [ "${n_skipped:-0}" -ge 3 ] && [ "${n_release:-0}" -ge 1 ] && [ "${n_argwired:-0}" -ge 1 ]; then
    pass_row "real --no-cargo --dry-run: $n_skipped skipped ($n_release release-time, $n_argwired arg-wired)"
else
    fail_row "real --no-cargo --dry-run skips both populations" \
        "skipped=${n_skipped:-0} release=${n_release:-0} argwired=${n_argwired:-0}"
fi

# ---------------------------------------------------------------------------
# 12. The wiring oracle knows the dispatcher, and a mutant that does not goes
#     RED against the SAME case table.
#
#     check_guards_are_wired.sh --self-test rows 3/4 assert that a workflow
#     whose ONLY content is `bash scripts/guard_tree.sh --no-cargo` wires the
#     derived subset. The mutant neuters dispatcher_wired() to return nothing
#     -- the pre-BSE-01 behaviour that reported 29 CI-run guards as dark -- and
#     must fail that table. Without this row, row 3 passing proves nothing.
# ---------------------------------------------------------------------------
wired_guard="$REPO_ROOT/scripts/check_guards_are_wired.sh"
wired_out="$(bash "$wired_guard" --self-test 2>&1)"
wired_rc=$?

mutdir="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $mutdir"
mkdir -p "$mutdir/scripts"
cp "$REPO_ROOT/scripts/guard_tree.sh" "$mutdir/scripts/guard_tree.sh"
sed 's#^    \[ -f "\$root/scripts/guard_tree.sh" \] || return 0$#    return 0#' \
    "$wired_guard" >"$mutdir/scripts/check_guards_are_wired.sh"
mut_out="$(bash "$mutdir/scripts/check_guards_are_wired.sh" --self-test 2>&1)"
mut_rc=$?
n_mut_row3="$(grep -c '^FAIL  row 3' <<<"$mut_out")"

if [ "$wired_rc" -eq 0 ] && [ "$mut_rc" -ne 0 ] && [ "${n_mut_row3:-0}" -gt 0 ]; then
    pass_row "check_guards_are_wired.sh knows the dispatcher; the no-dispatcher mutant goes RED"
else
    fail_row "check_guards_are_wired.sh knows the dispatcher, mutant goes RED" \
        "real_rc=$wired_rc mutant_rc=$mut_rc mutant_row3_fail=${n_mut_row3:-0}"
fi

# ---------------------------------------------------------------------------
# 13-16. The wired-elsewhere skip (PMAT-1062): a guard bare-invoked ONLY in a
#     workflow other than ci.yml, and never in ci.yml at all, is
#     `skipped: ... wired-elsewhere <workflow>` -- one row, not a failure.
#
#     13. bare-invoked only in book.yml            -> skipped: wired-elsewhere
#     14. the SAME guard also bare-invoked in ci.yml -> run: (ci.yml still
#         wires it for itself; another workflow naming it too changes nothing)
#     15. invoked by no workflow at all (dark)      -> run: (BSE-01's intent)
#     16. a mutant that neuters the new rule         -> case 13 goes RED,
#         proving 13 actually discriminates rather than passing by
#         construction (same poka-yoke shape as check #2 above).
# ---------------------------------------------------------------------------
mkdir -p "$fixture/.github/workflows"
printf 'jobs:\n  b:\n    steps:\n      - run: bash scripts/check_good.sh\n' \
    >"$fixture/.github/workflows/book.yml"

elsewhere_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_elsewhere_skip="$(grep -c '^skipped: scripts/check_good\.sh -- wired-elsewhere book\.yml$' <<<"$elsewhere_out")"

if [ "${n_elsewhere_skip:-0}" -eq 1 ]; then
    pass_row "13: bare-invoked only outside ci.yml -> skipped: wired-elsewhere <workflow>"
else
    fail_row "13: bare-invoked only outside ci.yml -> skipped: wired-elsewhere" \
        "matches=${n_elsewhere_skip:-0} out=$elsewhere_out"
fi

printf 'jobs:\n  c:\n    steps:\n      - run: bash scripts/check_good.sh\n' \
    >"$fixture/.github/workflows/ci.yml"
also_ci_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_also_ci_run="$(grep -c '^run: scripts/check_good\.sh$' <<<"$also_ci_out")"
n_also_ci_skip="$(grep -c 'check_good\.sh -- wired-elsewhere' <<<"$also_ci_out")"
rm -f "$fixture/.github/workflows/ci.yml"

if [ "${n_also_ci_run:-0}" -eq 1 ] && [ "${n_also_ci_skip:-0}" -eq 0 ]; then
    pass_row "14: also bare-invoked in ci.yml still runs (not wired-elsewhere)"
else
    fail_row "14: also bare-invoked in ci.yml still runs" \
        "run_rows=${n_also_ci_run:-0} skip_rows=${n_also_ci_skip:-0}"
fi

rm -rf "${fixture:?row 15: refusing to rm -rf an empty path}/.github"
dark_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_dark_run="$(grep -c '^run: scripts/check_good\.sh$' <<<"$dark_out")"

if [ "${n_dark_run:-0}" -eq 1 ]; then
    pass_row "15: invoked by no workflow at all still runs (dark, BSE-01 intent)"
else
    fail_row "15: invoked by no workflow at all still runs" "run_rows=${n_dark_run:-0}"
fi

mkdir -p "$fixture/.github/workflows"
printf 'jobs:\n  b:\n    steps:\n      - run: bash scripts/check_good.sh\n' \
    >"$fixture/.github/workflows/book.yml"
no_elsewhere_mutant="$fixture/scripts/guard_tree_no_elsewhere.sh"
sed 's/wf="\$(wired_elsewhere_in "\$base")"/wf=""/' "$fixture/scripts/guard_tree.sh" \
    >"$no_elsewhere_mutant"
chmod +x "$no_elsewhere_mutant"
mutant_elsewhere_out="$(cd "$fixture" && bash scripts/guard_tree_no_elsewhere.sh --dry-run 2>&1)"
n_mut_elsewhere_skip="$(grep -c 'check_good\.sh -- wired-elsewhere' <<<"$mutant_elsewhere_out")"
rm -rf "${fixture:?row 16: refusing to rm -rf an empty path}/.github"

if [ "${n_mut_elsewhere_skip:-0}" -eq 0 ]; then
    pass_row "16: mutant that drops the wired-elsewhere rule goes RED on case 13"
else
    fail_row "16: mutant that drops the wired-elsewhere rule goes RED on case 13" \
        "mutant still emitted a wired-elsewhere skip: ${n_mut_elsewhere_skip:-0}"
fi

# ---------------------------------------------------------------------------
# 17. Over the REAL repo, --no-cargo --dry-run lists check_book_cli_parity.sh
#     as wired-elsewhere -- the concrete finding this ticket exists to fix
#     (book.yml owns it, has no cargo/apr on the bare --no-cargo runner).
# ---------------------------------------------------------------------------
real_elsewhere="$(cd "$REPO_ROOT" && bash scripts/guard_tree.sh --no-cargo --dry-run 2>&1)"
n_real_book="$(grep -c '^skipped: scripts/check_book_cli_parity\.sh -- wired-elsewhere ci\.yml(book-build)$' <<<"$real_elsewhere")"

if [ "${n_real_book:-0}" -eq 1 ]; then
    pass_row "17: real --no-cargo --dry-run reports check_book_cli_parity.sh as wired-elsewhere ci.yml(book-build)"
else
    fail_row "17: real --no-cargo --dry-run reports check_book_cli_parity.sh as wired-elsewhere" \
        "matches=${n_real_book:-0}"
fi

# ---------------------------------------------------------------------------
# 18-20. The unwired-baseline skip (PMAT-1062): a guard NAMED in
#     scripts/unwired_guards_baseline.txt -- check_guards_are_wired.sh's own
#     shrink-only ledger of already-accepted unwired guards -- is
#     `skipped: ... unwired-baseline (shrink-only ledger)`, not run.
#
#     18. planting the ledger with the guard's name -> skipped
#     19. the control: removing it from the ledger -> run: (a runner that
#         skipped everything would pass 18 on its own without this)
#     20. a mutant that ignores the ledger entirely -> case 18 goes RED,
#         proving 18 actually discriminates (same poka-yoke shape as #2, #16)
# ---------------------------------------------------------------------------
printf 'check_fail_alpha.sh\n' >"$fixture/scripts/unwired_guards_baseline.txt"
ledger_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_ledger_skip="$(grep -c '^skipped: scripts/check_fail_alpha\.sh -- unwired-baseline (shrink-only ledger)$' <<<"$ledger_out")"

if [ "${n_ledger_skip:-0}" -eq 1 ]; then
    pass_row "18: a guard named in unwired_guards_baseline.txt -> skipped: unwired-baseline"
else
    fail_row "18: a guard named in unwired_guards_baseline.txt -> skipped: unwired-baseline" \
        "matches=${n_ledger_skip:-0} out=$ledger_out"
fi

rm -f "$fixture/scripts/unwired_guards_baseline.txt"
noledger_out="$(cd "$fixture" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_noledger_run="$(grep -c '^run: scripts/check_fail_alpha\.sh$' <<<"$noledger_out")"

if [ "${n_noledger_run:-0}" -eq 1 ]; then
    pass_row "19: removing the guard from the ledger runs it again (control)"
else
    fail_row "19: removing the guard from the ledger runs it again" \
        "run_rows=${n_noledger_run:-0}"
fi

printf 'check_fail_alpha.sh\n' >"$fixture/scripts/unwired_guards_baseline.txt"
no_ledger_mutant="$fixture/scripts/guard_tree_no_ledger.sh"
sed 's/if is_unwired_baseline "\$base"; then/if false; then/' "$fixture/scripts/guard_tree.sh" \
    >"$no_ledger_mutant"
chmod +x "$no_ledger_mutant"
mutant_ledger_out="$(cd "$fixture" && bash scripts/guard_tree_no_ledger.sh --dry-run 2>&1)"
n_mut_ledger_skip="$(grep -c 'check_fail_alpha\.sh -- unwired-baseline' <<<"$mutant_ledger_out")"
rm -f "$fixture/scripts/unwired_guards_baseline.txt"

if [ "${n_mut_ledger_skip:-0}" -eq 0 ]; then
    pass_row "20: mutant that ignores the ledger goes RED on case 18"
else
    fail_row "20: mutant that ignores the ledger goes RED on case 18" \
        "mutant still emitted an unwired-baseline skip: ${n_mut_ledger_skip:-0}"
fi

# ---------------------------------------------------------------------------
# 21. Over the REAL repo, --dry-run (the full universe, since every ledgered
#     guard here happens to be cargo-classified and so never enters the
#     --no-cargo subset) lists at least one ledgered guard as unwired-baseline.
# ---------------------------------------------------------------------------
real_ledger="$(cd "$REPO_ROOT" && bash scripts/guard_tree.sh --dry-run 2>&1)"
n_real_ledger="$(grep -c -- '-- unwired-baseline (shrink-only ledger)$' <<<"$real_ledger")"

if [ "${n_real_ledger:-0}" -ge 1 ]; then
    pass_row "21: real --dry-run reports at least one ledgered guard as unwired-baseline ($n_real_ledger)"
else
    fail_row "21: real --dry-run reports at least one ledgered guard as unwired-baseline" \
        "matches=${n_real_ledger:-0}"
fi

# ---------------------------------------------------------------------------
# 22-27. A PASSING guard's UNMEASURED / SUMMARY lines reach the log (#3651).
#     guard_tree.sh recorded a passing guard as its label alone, so a guard
#     that exits 0 on "not measured here" and one that measured and passed
#     printed the same `PASS` row. The fixture holds one guard per shape; the
#     rows assert what is surfaced AND what is not, and 27 deletes the
#     surfacing and proves 22 and 23 turn RED.
# ---------------------------------------------------------------------------
sfix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $sfix"
mkdir -p "$sfix/.empty-git-template" "$sfix/scripts"
git -C "$sfix" init -q --template="$sfix/.empty-git-template"
git -C "$sfix" config user.email test@example.invalid
git -C "$sfix" config user.name "guard_tree_test"
cp "$GUARD_TREE" "$sfix/scripts/guard_tree.sh"
printf '#!/usr/bin/env bash\necho "noise before"\necho "UNMEASURED runner=r1 reason=no-pin -- not measured here"\nexit 0\n' \
    >"$sfix/scripts/check_s_unmeasured.sh"
printf '#!/usr/bin/env bash\necho "SUMMARY PASS verdict=Pass runner=r2 pv=/x version=9"\necho "detail line"\nexit 0\n' \
    >"$sfix/scripts/check_s_summary.sh"
printf '#!/usr/bin/env bash\necho "ok    row 3 the word UNMEASURED mid-line and SUMMARY mid-line are not markers"\necho "UNMEASUREDX is not the word"\nexit 0\n' \
    >"$sfix/scripts/check_s_midline.sh"
printf '#!/usr/bin/env bash\nexit 0\n' >"$sfix/scripts/check_s_silent.sh"
printf '#!/usr/bin/env bash\nfor i in 1 2 3 4 5 6 7; do echo "SUMMARY line $i"; done\nexit 0\n' \
    >"$sfix/scripts/check_s_chatty.sh"
git -C "$sfix" add -A
git -C "$sfix" -c commit.gpgsign=false commit -q -m fixture

s_out="$(cd "$sfix" && bash scripts/guard_tree.sh 2>&1)"
# the row a guard's line lands under: the nearest PASS/FAIL row above it
under() { # under <guard-basename> -> the surfaced lines beneath that guard's [run] row
    awk -v g="scripts/$1 [run]" '
        /^(PASS|FAIL)  / { cur = ($0 == "PASS  " g || $0 == "FAIL  " g); next }
        cur && /^      ~ / { print }
    ' <<<"$s_out"
}

u="$(under check_s_unmeasured.sh)"
if [ "$u" = "      ~ UNMEASURED runner=r1 reason=no-pin -- not measured here" ]; then
    pass_row "22: a passing guard's UNMEASURED line is surfaced under its PASS row (no opt-in)"
else
    fail_row "22: a passing guard's UNMEASURED line is surfaced under its PASS row" "got [$u] in: $s_out"
fi

u="$(under check_s_summary.sh)"
if [ "$u" = "      ~ SUMMARY PASS verdict=Pass runner=r2 pv=/x version=9" ]; then
    pass_row "23: a passing guard's SUMMARY line is surfaced; its other output is not"
else
    fail_row "23: a passing guard's SUMMARY line is surfaced" "got [$u]"
fi

u="$(under check_s_midline.sh)"
if [ -z "$u" ]; then
    pass_row "24: the words mid-line (or as a prefix of another word) are not markers"
else
    fail_row "24: the words mid-line are not markers" "surfaced [$u]"
fi

u="$(under check_s_silent.sh)"
if [ -z "$u" ] && grep -qx 'PASS  scripts/check_s_silent.sh \[run\]' <<<"$s_out"; then
    pass_row "25: a silent passing guard prints its PASS row and nothing under it"
else
    fail_row "25: a silent passing guard prints only its PASS row" "got [$u]"
fi

u="$(under check_s_chatty.sh)"
n_u="$(grep -c . <<<"$u")"
if [ "${n_u:-0}" -eq 6 ] && grep -qx '      ~ (+2 more UNMEASURED/SUMMARY line(s))' <<<"$u"; then
    pass_row "26: seven SUMMARY lines are capped at 5 plus a (+2 more) count"
else
    fail_row "26: SUMMARY lines are capped at 5 plus a count" "got $n_u line(s): [$u]"
fi

# 27. The mutant: surfacing deleted. 22 and 23 must turn RED over the same fixture.
sed 's/^            surface_pass_summary "\$w_cap" >> "\$w_rows"$/            :/' \
    "$GUARD_TREE" >"$sfix/scripts/guard_tree.sh"
if cmp -s "$GUARD_TREE" "$sfix/scripts/guard_tree.sh"; then
    fail_row "27: mutant with the surfacing deleted" "the sed did not apply -- the mutant is the original"
else
    s_out="$(cd "$sfix" && bash scripts/guard_tree.sh 2>&1)"
    if [ -z "$(under check_s_unmeasured.sh)" ] && [ -z "$(under check_s_summary.sh)" ]; then
        pass_row "27: mutant with the surfacing deleted loses rows 22 and 23 (the assertion can fail)"
    else
        fail_row "27: mutant with the surfacing deleted" "rows 22/23 still green under the mutant"
    fi
fi
cp "$GUARD_TREE" "$sfix/scripts/guard_tree.sh"

# ---------------------------------------------------------------------------
# 28-31 (#4108). A run that executed nothing is not a pass. MEASURED on lambda:
#     two concurrent `make gate` runs, guard_tree's scratch dir vanished, the
#     tally loop read nothing from the missing plan, and the run printed
#     "0 checks, 0 failed" and exited 0. The fixture reproduces the incident
#     exactly -- a guard that deletes $GUARD_TREE_RUN_DIR (workers inherit it)
#     -- and the mutant deletes the new check, so each assertion can fail.
# ---------------------------------------------------------------------------
vmutant_of() { # vmutant_of SRC DST -- guard_tree.sh with the #4108 vacuity block deleted; rc 1 if the edit is wrong
    sed '/^# #4108 -- VACUITY IS A FAILURE\./,/^printf .dispatch: up to/{/^printf .dispatch: up to/!d;}' "$1" >"$2"
    # The mutant must DIFFER from the source AND keep the summary tail. A drifted end anchor makes the sed range
    # run to EOF, and a script truncated there also exits 0 -- a false PASS for rows 29/31 (review lane B).
    ! cmp -s "$1" "$2" && grep -q '^printf .%d checks, %d failed' "$2" && ! grep -q '#4108 -- VACUITY' "$2"
}
vfix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $vfix"
mkdir -p "$vfix/.empty-git-template" "$vfix/scripts"
git -C "$vfix" init -q --template="$vfix/.empty-git-template"
git -C "$vfix" config user.email test@example.invalid
git -C "$vfix" config user.name guard_tree_test
cp "$GUARD_TREE" "$vfix/scripts/guard_tree.sh"
printf '#!/usr/bin/env bash\nexit 0\n' >"$vfix/scripts/check_v_good.sh"
printf '#!/usr/bin/env bash\nrm -rf "${GUARD_TREE_RUN_DIR:?}"\nexit 0\n' >"$vfix/scripts/check_v_vanish.sh"
git -C "$vfix" add -A
git -C "$vfix" -c commit.gpgsign=false commit -q -m vfixture

v_out="$(cd "$vfix" && bash scripts/guard_tree.sh 2>&1)"
v_rc=$?
if [ "$v_rc" -ne 0 ] && grep -q 'was lost or truncated mid-run' <<<"$v_out"; then
    pass_row "28: a scratch dir lost mid-run fails with a named reason (rc=$v_rc), never '0 checks, 0 failed' exit 0"
else
    fail_row "28: a scratch dir lost mid-run" "rc=$v_rc; tail: $(tail -3 <<<"$v_out" | tr '\n' '|')"
fi

if ! vmutant_of "$GUARD_TREE" "$vfix/scripts/guard_tree.sh"; then
    fail_row "29: mutant without the #4108 check" "vmutant_of did not produce the intended mutant (no-op or truncated)"
else
    vm_out="$(cd "$vfix" && bash scripts/guard_tree.sh 2>&1)"
    vm_rc=$?
    if [ "$vm_rc" -eq 0 ] && grep -q '^0 checks, 0 failed$' <<<"$vm_out"; then
        pass_row "29: mutant without the #4108 check reproduces the incident (0 checks, 0 failed, exit 0) -- row 28 can fail"
    else
        fail_row "29: mutant without the #4108 check" "expected the vacuous exit 0; rc=$vm_rc"
    fi
fi

# 30/31: an EMPTY guard universe -- nothing to run is a vacuous answer, not a green one
efix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $efix"
mkdir -p "$efix/.empty-git-template" "$efix/scripts"
git -C "$efix" init -q --template="$efix/.empty-git-template"
git -C "$efix" config user.email test@example.invalid
git -C "$efix" config user.name guard_tree_test
cp "$GUARD_TREE" "$efix/scripts/guard_tree.sh"
git -C "$efix" add -A
git -C "$efix" -c commit.gpgsign=false commit -q -m efixture

e_out="$(cd "$efix" && bash scripts/guard_tree.sh 2>&1)"
e_rc=$?
if [ "$e_rc" -ne 0 ] && grep -q '0 checks executed' <<<"$e_out"; then
    pass_row "30: an empty guard universe fails as vacuous (rc=$e_rc)"
else
    fail_row "30: an empty guard universe" "rc=$e_rc; tail: $(tail -3 <<<"$e_out" | tr '\n' '|')"
fi
if ! vmutant_of "$GUARD_TREE" "$efix/scripts/guard_tree.sh"; then
    em_rc=-1
    em_out="vmutant_of did not produce the intended mutant (no-op or truncated)"
else
    em_out="$(cd "$efix" && bash scripts/guard_tree.sh 2>&1)"
    em_rc=$?
fi
if [ "$em_rc" -eq 0 ] && grep -q '^0 checks, 0 failed$' <<<"$em_out"; then
    pass_row "31: mutant without the #4108 check passes the empty universe -- row 30 can fail"
else
    fail_row "31: mutant without the #4108 check" "expected the vacuous exit 0 on the empty universe; rc=$em_rc; $(tail -1 <<<"$em_out")"
fi

# 32 (review lane A): the plan TRUNCATED in place, dir intact -- the tally reads fewer lines than were planned
tfix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $tfix"
mkdir -p "$tfix/.empty-git-template" "$tfix/scripts"
git -C "$tfix" init -q --template="$tfix/.empty-git-template"
git -C "$tfix" config user.email test@example.invalid
git -C "$tfix" config user.name guard_tree_test
cp "$GUARD_TREE" "$tfix/scripts/guard_tree.sh"
printf '#!/usr/bin/env bash\nexit 0\n' >"$tfix/scripts/check_t_good.sh"
cat >"$tfix/scripts/check_t_truncate.sh" <<'SH'
#!/usr/bin/env bash
truncate -s 0 "${GUARD_TREE_RUN_DIR:?}/plan"
exit 0
SH
git -C "$tfix" add -A
git -C "$tfix" -c commit.gpgsign=false commit -q -m tfixture
t_out="$(cd "$tfix" && bash scripts/guard_tree.sh 2>&1)"
t_rc=$?
if [ "$t_rc" -ne 0 ] && grep -q 'the plan held 2 guard(s) and 0 were accounted' <<<"$t_out"; then
    pass_row "32: a plan truncated in place fails naming planned vs accounted (rc=$t_rc)"
else
    fail_row "32: a plan truncated in place" "rc=$t_rc; tail: $(tail -3 <<<"$t_out" | tr '\n' '|')"
fi
# 33 (gemini review lane 1): row 32's mutant -- without the #4108 check the truncated plan goes back to exit 0
if ! vmutant_of "$GUARD_TREE" "$tfix/scripts/guard_tree.sh"; then
    fail_row "33: mutant without the #4108 check" "vmutant_of did not produce the intended mutant (no-op or truncated)"
else
    tm_out="$(cd "$tfix" && bash scripts/guard_tree.sh 2>&1)"
    tm_rc=$?
    if [ "$tm_rc" -eq 0 ] && ! grep -q 'accounted' <<<"$tm_out"; then
        pass_row "33: mutant without the #4108 check passes the truncated plan -- row 32 can fail"
    else
        fail_row "33: mutant without the #4108 check" "expected the vacuous exit 0; rc=$tm_rc"
    fi
fi
cp "$GUARD_TREE" "$tfix/scripts/guard_tree.sh"

# 34/35 (gemini review, lane 1): a guard tracked in git but MISSING from disk is dropped
# silently by grep -L/-l in the --no-cargo / --cargo-only subsets (what CI runs; the
# default `all` universe keeps it and fails it loudly), so it would never be planned. The run must refuse; the mutant
# without the universe check runs the rest and exits 0 with the guard silently gone.
ufix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $ufix"
mkdir -p "$ufix/.empty-git-template" "$ufix/scripts"
git -C "$ufix" init -q --template="$ufix/.empty-git-template"
git -C "$ufix" config user.email test@example.invalid
git -C "$ufix" config user.name guard_tree_test
cp "$GUARD_TREE" "$ufix/scripts/guard_tree.sh"
printf '#!/usr/bin/env bash\nexit 0\n' >"$ufix/scripts/check_u_good.sh"
printf '#!/usr/bin/env bash\nexit 1\n' >"$ufix/scripts/check_u_gone.sh"
git -C "$ufix" add -A
git -C "$ufix" -c commit.gpgsign=false commit -q -m ufixture
rm -f "$ufix/scripts/check_u_gone.sh"
u_out="$(cd "$ufix" && bash scripts/guard_tree.sh --no-cargo 2>&1)"
u_rc=$?
if [ "$u_rc" -ne 0 ] && grep -q 'missing from disk or unreadable: scripts/check_u_gone.sh' <<<"$u_out"; then
    pass_row "34: a tracked guard missing from disk fails the run by name (rc=$u_rc), never dropped unseen"
else
    fail_row "34: a tracked guard missing from disk" "rc=$u_rc; tail: $(tail -3 <<<"$u_out" | tr '\n' '|')"
fi
ud_out="$(cd "$ufix" && bash scripts/guard_tree.sh --dry-run --no-cargo 2>&1)"
ud_rc=$?
if [ "$ud_rc" -ne 0 ] && grep -q 'missing from disk or unreadable: scripts/check_u_gone.sh' <<<"$ud_out"; then
    pass_row "34b: --dry-run refuses a tracked guard missing from disk too (rc=$ud_rc) -- the wiring meta-guard reads it"
else
    fail_row "34b: --dry-run refuses a tracked guard missing from disk" "rc=$ud_rc; tail: $(tail -2 <<<"$ud_out" | tr '\n' '|')"
fi
python3 - "$GUARD_TREE" "$ufix/scripts/guard_tree.sh" <<'PY2'
import sys
s = open(sys.argv[1]).read()
a = s.index("# #4108 (gemini review, lane 1) -- THE UNIVERSE ITSELF")
b = s.index('guards="$(universe_for_subset)"')
open(sys.argv[2], "w").write(s[:a] + s[b:])
PY2
if cmp -s "$GUARD_TREE" "$ufix/scripts/guard_tree.sh"; then
    fail_row "35: mutant without the universe check" "the edit did not apply -- the mutant is the original"
else
    um_out="$(cd "$ufix" && bash scripts/guard_tree.sh --no-cargo 2>&1)"
    um_rc=$?
    # grep's own "No such file" may name it on stderr; what matters is that no row RAN it
    if [ "$um_rc" -eq 0 ] && ! grep -q 'check_u_gone\.sh \[run\]' <<<"$um_out"; then
        pass_row "35: mutant without the universe check exits 0 with the missing guard silently gone -- row 34 can fail"
    else
        fail_row "35: mutant without the universe check" "expected a silent exit 0; rc=$um_rc"
    fi
fi

# 36 (ph5 lane 1): an UNREADABLE tracked guard is refused like a missing one (grep -L
# skips both). Skipped when running as root, where mode 000 is still readable.
cp "$GUARD_TREE" "$ufix/scripts/guard_tree.sh"   # row 35 left its mutant here
if [ "$(id -u)" -ne 0 ]; then
    printf '#!/usr/bin/env bash\nexit 1\n' >"$ufix/scripts/check_u_gone.sh"
    chmod 000 "$ufix/scripts/check_u_gone.sh"
    r_out="$(cd "$ufix" && bash scripts/guard_tree.sh --no-cargo 2>&1)"
    r_rc=$?
    chmod 644 "$ufix/scripts/check_u_gone.sh"
    if [ "$r_rc" -ne 0 ] && grep -q 'unreadable: scripts/check_u_gone.sh' <<<"$r_out"; then
        pass_row "36: an unreadable tracked guard is refused by name (rc=$r_rc), never dropped unseen"
    else
        fail_row "36: an unreadable tracked guard" "rc=$r_rc; tail: $(tail -2 <<<"$r_out" | tr '\n' '|')"
    fi
fi
# 37 (ph5 lane 1): --dry-run fails when it reads back fewer plan rows than it planned. A
# guard's --help cannot run in a dry-run, so the plan is cut by a fake `sed` that eats it:
# the plan is written by printf, read back by the while loop -- truncate it via PATH shim.
dfix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $dfix"
mkdir -p "$dfix/.empty-git-template" "$dfix/scripts" "$dfix/shim"
git -C "$dfix" init -q --template="$dfix/.empty-git-template"
git -C "$dfix" config user.email test@example.invalid
git -C "$dfix" config user.name guard_tree_test
printf '#!/usr/bin/env bash\nexit 0\n' >"$dfix/scripts/check_d_a.sh"
printf '#!/usr/bin/env bash\nexit 0\n' >"$dfix/scripts/check_d_b.sh"
python3 - "$GUARD_TREE" "$dfix/scripts/guard_tree.sh" <<'PY3'
import sys
s = open(sys.argv[1]).read()
anchor = "TAB=\"$(printf '\\t')\"\n"
assert s.count(anchor) == 1, "anchor"
# test hook, applied to the FIXTURE copy only: empty the plan between write and read-back
s = s.replace(anchor, anchor + ': > "$PLAN"\n')
open(sys.argv[2], "w").write(s)
PY3
git -C "$dfix" add -A
git -C "$dfix" -c commit.gpgsign=false commit -q -m dfixture
d_out="$(cd "$dfix" && bash scripts/guard_tree.sh --dry-run 2>&1)"
d_rc=$?
if [ "$d_rc" -ne 0 ] && grep -q 'the plan held 2 guard(s) and the dry-run recovered 0' <<<"$d_out"; then
    pass_row "37: --dry-run refuses a plan it cannot recover whole (rc=$d_rc), never '0 to run, 0 skipped' exit 0"
else
    fail_row "37: --dry-run refuses a plan it cannot recover whole" "rc=$d_rc; out: $(tr '\n' '|' <<<"$d_out" | cut -c1-200)"
fi

# 37m: row 37's mutant -- the fixture hook kept, the dry-run's plan-recovery check deleted.
python3 - "$dfix/scripts/guard_tree.sh" <<'PY4'
import sys
p = sys.argv[1]; s = open(p).read()
a = s.index('    # #4108 (ph5 lane 1): the dry-run answers for the whole plan')
b = s.index('    # #4108 (ph9 review, sonnet lane)')
open(p, "w").write(s[:a] + s[b:])
PY4
dm_out="$(cd "$dfix" && bash scripts/guard_tree.sh --dry-run 2>&1)"
dm_rc=$?
if [ "$dm_rc" -eq 0 ] && grep -q '^0 to run, 0 skipped$' <<<"$dm_out"; then
    pass_row "37m: mutant without the plan-recovery check prints '0 to run, 0 skipped' exit 0 -- row 37 can fail"
else
    fail_row "37m: mutant without the plan-recovery check" "expected a silent exit 0; rc=$dm_rc"
fi

# 38 (#4108 ph9, sonnet lane): --dry-run over an EMPTY universe is vacuous and fails, as the
# run path's "0 checks executed" does. 38m: the mutant without that check exits 0 on nothing.
efix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $efix"
mkdir -p "$efix/.empty-git-template" "$efix/scripts"
git -C "$efix" init -q --template="$efix/.empty-git-template"
git -C "$efix" config user.email test@example.invalid
git -C "$efix" config user.name guard_tree_test
cp "$GUARD_TREE" "$efix/scripts/guard_tree.sh"
git -C "$efix" add -A
git -C "$efix" -c commit.gpgsign=false commit -q -m efixture
e_out="$(cd "$efix" && bash scripts/guard_tree.sh --dry-run 2>&1)"
e_rc=$?
if [ "$e_rc" -ne 0 ] && grep -q 'guard_tree \[vacuous\] -- the dry-run planned 0' <<<"$e_out"; then
    pass_row "38: --dry-run over an empty universe fails as vacuous (rc=$e_rc)"
else
    fail_row "38: --dry-run over an empty universe" "rc=$e_rc; out: $(tr '\n' '|' <<<"$e_out" | cut -c1-200)"
fi
python3 - "$GUARD_TREE" "$efix/scripts/guard_tree.sh" <<'PY5'
import sys
s = open(sys.argv[1]).read()
a = s.index('    # #4108 (ph9 review, sonnet lane)')
b = s.index('        exit 1\n    fi\n    exit 0\nfi\n', a) + len('        exit 1\n    fi\n')
open(sys.argv[2], "w").write(s[:a] + s[b:])
PY5
em_out="$(cd "$efix" && bash scripts/guard_tree.sh --dry-run 2>&1)"
em_rc=$?
if [ "$em_rc" -eq 0 ] && grep -q '^0 to run, 0 skipped$' <<<"$em_out"; then
    pass_row "38m: mutant without the dry-run vacuity check exits 0 on an empty universe -- row 38 can fail"
else
    fail_row "38m: mutant without the dry-run vacuity check" "expected a silent exit 0; rc=$em_rc"
fi

# 39 (#4108 ph9, gemini lane): a subset listing that comes back SHORT fails the run. The
# fixture's cargo-only listing is cut by one (a hook on the FIXTURE copy only: grep losing a
# file it could not read); --cargo-only must refuse by the partition count. 39m: the mutant
# without the partition check runs the short list and exits 0 with a cargo guard never run.
pfix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $pfix"
mkdir -p "$pfix/.empty-git-template" "$pfix/scripts"
git -C "$pfix" init -q --template="$pfix/.empty-git-template"
git -C "$pfix" config user.email test@example.invalid
git -C "$pfix" config user.name guard_tree_test
printf '#!/usr/bin/env bash\n# runs cargo test in CI\nexit 0\n' >"$pfix/scripts/check_p_a.sh"
printf '#!/usr/bin/env bash\n# runs cargo test in CI\nexit 0\n' >"$pfix/scripts/check_p_b.sh"
printf '#!/usr/bin/env bash\nexit 0\n' >"$pfix/scripts/check_p_free.sh"
python3 - "$GUARD_TREE" "$pfix/scripts/guard_tree.sh" <<'PY6'
import sys
s = open(sys.argv[1]).read()
a = 'guard_universe | xargs -r grep -lE "$CARGO_RE"\n'
assert s.count(a) == 1, "anchor"
s = s.replace(a, 'guard_universe | xargs -r grep -lE "$CARGO_RE" | head -n -1\n')
open(sys.argv[2], "w").write(s)
PY6
git -C "$pfix" add -A
git -C "$pfix" -c commit.gpgsign=false commit -q -m pfixture
p_out="$(cd "$pfix" && bash scripts/guard_tree.sh --cargo-only 2>&1)"
p_rc=$?
if [ "$p_rc" -ne 0 ] && grep -q '3 tracked guard(s), but the cargo-free (1) and cargo-only (1) listings cover 2' <<<"$p_out"; then
    pass_row "39: a subset listing one guard short fails the run by the partition count (rc=$p_rc)"
else
    fail_row "39: a subset listing one guard short" "rc=$p_rc; out: $(tr '\n' '|' <<<"$p_out" | cut -c1-240)"
fi
python3 - "$pfix/scripts/guard_tree.sh" <<'PY7'
import sys
p = sys.argv[1]; s = open(p).read()
a = s.index('# #4108 (ph9 review, gemini lane)')
b = s.index('RUN_DIR="$(mktemp -d)"')
open(p, "w").write(s[:a] + s[b:])
PY7
pm_out="$(cd "$pfix" && bash scripts/guard_tree.sh --cargo-only 2>&1)"
pm_rc=$?
if [ "$pm_rc" -eq 0 ] && grep -q '^1 checks, 0 failed$' <<<"$pm_out"; then
    pass_row "39m: mutant without the partition check runs 1 of 2 cargo guards and exits 0 -- row 39 can fail"
else
    fail_row "39m: mutant without the partition check" "expected a silent exit 0 on 1 check; rc=$pm_rc; tail: $(tail -2 <<<"$pm_out" | tr '\n' '|')"
fi

# ---------------------------------------------------------------------------
# 50-52 (#4046): the --help probe is BOUNDED. A guard that ignores --help used
# to run its whole body inside the probe; the CRUX judge's worker doubled to
# ~22 min and guard-tree hit its 30-min job timeout. Fixture: a guard that
# ignores every argument and sleeps. 50: it is reported by name as PROBE-TIMEOUT.
# 51: the run stays bounded (probe cut at 1 s, plus one real run). 52: the
# mutant with the timeout removed loses 50 (the assertion can fail).
# ---------------------------------------------------------------------------
pfix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $pfix"
mkdir -p "$pfix/.empty-git-template" "$pfix/scripts"
git -C "$pfix" init -q --template="$pfix/.empty-git-template"
git -C "$pfix" config user.email test@example.invalid
git -C "$pfix" config user.name "guard_tree_test"
cp "$GUARD_TREE" "$pfix/scripts/guard_tree.sh"
# The body records each COMPLETED run after its sleep: a probe cut at the timeout
# records nothing, so a bounded tree leaves exactly one line and an unbounded
# one leaves two. No clock is read (DET002).
printf '#!/usr/bin/env bash\n# ignores every argument, --help included\nsleep 4\necho ran >> "%s/body-runs"\nexit 0\n' "$pfix" >"$pfix/scripts/check_p_deaf.sh"
git -C "$pfix" add -A && git -C "$pfix" commit -q -m fixture
p_rc=0
p_out="$(cd "$pfix" && GUARD_TREE_HELP_TIMEOUT=1 bash scripts/guard_tree.sh 2>&1)" || p_rc=$?
p_runs="$(grep -c . "$pfix/body-runs" 2>/dev/null)"
if grep -q '^PROBE-TIMEOUT scripts/check_p_deaf.sh' <<<"$p_out"; then
    pass_row "50: a guard that ignores --help is named as PROBE-TIMEOUT"
else
    fail_row "50: a guard that ignores --help is named as PROBE-TIMEOUT" "$(tail -n 5 <<<"$p_out" | tr '\n' '|')"
fi
if [ "$p_rc" -ne 0 ] && grep -q '^FAIL  scripts/check_p_deaf.sh \[help-probe\]' <<<"$p_out"; then
    pass_row "50b: P-05 PROBE-TIMEOUT fails guard_tree.sh (rc=$p_rc)"
else
    fail_row "50b: P-05 PROBE-TIMEOUT fails guard_tree.sh" "rc=$p_rc"
fi
if [ "${p_runs:-0}" = 1 ]; then
    pass_row "51: the body completed exactly once (the probe was cut before it; unbounded would be 2)"
else
    fail_row "51: the body completed exactly once" "completed runs: ${p_runs:-0}"
fi
sed 's/help_out="$(timeout "${GUARD_TREE_HELP_TIMEOUT:-10}" bash "$g" --help 2>&1)"/help_out="$(bash "$g" --help 2>\&1)"/' \
    "$GUARD_TREE" >"$pfix/scripts/guard_tree.sh"
if cmp -s "$GUARD_TREE" "$pfix/scripts/guard_tree.sh"; then
    fail_row "52: mutant with the probe timeout removed" "the sed did not apply -- the mutant is the original"
else
    p_out="$(cd "$pfix" && GUARD_TREE_HELP_TIMEOUT=1 bash scripts/guard_tree.sh 2>&1)"
    if grep -q '^PROBE-TIMEOUT' <<<"$p_out"; then
        fail_row "52: mutant with the probe timeout removed" "row 50's assertion still holds under the mutant"
    else
        pass_row "52: mutant with the probe timeout removed loses row 50 (the assertion can fail)"
    fi
fi
cp "$GUARD_TREE" "$pfix/scripts/guard_tree.sh"

# ---------------------------------------------------------------------------
# 53-55 (#4046): THE SERIAL LANE. A guard carrying `# guard-tree: serial` runs
# after the pool, alone. Fixture: one serial guard and two pool guards that append
# start/end events to one log (append order, no clock). 53: nothing interleaves
# with the serial guard. 54: its verdict is still reported. 55: the mutant with the
# serial routing removed shows the overlap (the assertion can fail).
# ---------------------------------------------------------------------------
lfix="$(mktemp -d)" || exit 1
cleanup_dirs="$cleanup_dirs $lfix"
mkdir -p "$lfix/.empty-git-template" "$lfix/scripts"
git -C "$lfix" init -q --template="$lfix/.empty-git-template"
git -C "$lfix" config user.email test@example.invalid
git -C "$lfix" config user.name "guard_tree_test"
cp "$GUARD_TREE" "$lfix/scripts/guard_tree.sh"
for nm in l_pool_a l_pool_b; do
    printf '#!/usr/bin/env bash\n[ "${1:-}" = --help ] && { echo usage; exit 0; }\necho "start %s" >> "%s/events"\nsleep 2\necho "end %s" >> "%s/events"\nexit 0\n' \
        "$nm" "$lfix" "$nm" "$lfix" >"$lfix/scripts/check_$nm.sh"
done
printf '#!/usr/bin/env bash\n# guard-tree: serial\n[ "${1:-}" = --help ] && { echo usage; exit 0; }\necho "start l_serial" >> "%s/events"\nsleep 2\necho "end l_serial" >> "%s/events"\nexit 0\n' \
    "$lfix" "$lfix" >"$lfix/scripts/check_l_serial.sh"
git -C "$lfix" add -A && git -C "$lfix" commit -q -m fixture
serial_alone() { # -> 0 iff no other guard is running at any point while l_serial runs
    # An event inside the serial window is not the only overlap: a pool guard that
    # started BEFORE l_serial and ended AFTER it leaves the window empty. Count the
    # guards still open when l_serial starts (#4439: a|b|serial-start|serial-end|a|b
    # read as "alone").
    awk '/^start l_serial$/{if (open > 0) bad=1; f=1; next}
         /^end l_serial$/{f=0; next}
         f{bad=1}
         /^start /{open++} /^end /{open--}
         END{exit bad}' "$lfix/events"
}
: > "$lfix/events"
l_out="$(cd "$lfix" && GUARD_TREE_JOBS=8 bash scripts/guard_tree.sh 2>&1)"
if [ "$(grep -c . "$lfix/events")" = 6 ] && serial_alone; then
    pass_row "53: a serial-marked guard never overlaps another guard"
else
    fail_row "53: a serial-marked guard never overlaps another guard" "$(tr '\n' '|' < "$lfix/events")"
fi
if grep -q '^PASS  scripts/check_l_serial.sh \[run\]' <<<"$l_out"; then
    pass_row "54: the serial guard's verdict is still reported"
else
    fail_row "54: the serial guard's verdict is still reported" "$(tail -n 5 <<<"$l_out" | tr '\n' '|')"
fi
sed "s/    if grep -qx '# guard-tree: serial' \"\$g\" 2>\/dev\/null; then/    if false; then/" \
    "$GUARD_TREE" >"$lfix/scripts/guard_tree.sh"
if cmp -s "$GUARD_TREE" "$lfix/scripts/guard_tree.sh"; then
    fail_row "55: mutant with the serial routing removed" "the sed did not apply -- the mutant is the original"
else
    : > "$lfix/events"
    (cd "$lfix" && GUARD_TREE_JOBS=8 bash scripts/guard_tree.sh >/dev/null 2>&1)
    if serial_alone; then
        fail_row "55: mutant with the serial routing removed" "no overlap under the mutant: $(tr '\n' '|' < "$lfix/events")"
    else
        pass_row "55: mutant with the serial routing removed overlaps (row 53 can fail)"
    fi
fi
cp "$GUARD_TREE" "$lfix/scripts/guard_tree.sh"

# 56-58 (#6255): guard-cargo's --shard I/K partition and the --verdict fan-in.
cg="$REPO_ROOT/scripts/ci_guards.sh"
full56="$(bash "$cg" --list guard-cargo | grep -v '^==' | awk '{print $1}' | sort)"
# The state writers of the manifest, derived from the YAML (not from the code under test): each step block that
# appends to GITHUB_PATH/GITHUB_ENV, counted between the manifest job and the next job.
writers56="$(awk '/^  guard-cargo-steps:/{on=1;next} on&&/^  [a-z]/{on=0} on&&/^      - /{n++} on&&/(>>|tee -a) *"?\$\{?GITHUB_(PATH|ENV)/&&n!=last{c++;last=n} END{print c+0}' "$REPO_ROOT/ci/sections.yml")"
bad56=""
for k in 1 2 3 4 5; do
    u=""
    for ((i = 1; i <= k; i++)); do u+="$(bash "$cg" --list --shard "$i/$k" guard-cargo | grep -v '^==' | awk '{print $1}')"$'\n'; done
    [ "$(sort -u <<<"$u" | grep -v '^$')" = "$full56" ] || bad56+=" union@K=$k"
    once="$(grep -v '^$' <<<"$u" | sort | uniq -c | awk '$1 == 1' | wc -l)"
    all="$(grep -v '^$' <<<"$u" | sort | uniq -c | awk -v k="$k" '$1 == k' | wc -l)"
    n56="$(wc -l <<<"$full56")"
    if [ "$k" -eq 1 ]; then [ "$once" -eq "$n56" ] || bad56+=" K=1:$once"
    else
        [ "$all" -eq "$writers56" ] && [ "$once" -eq $((n56 - writers56)) ] || bad56+=" K=$k:once=$once,all=$all,writers=$writers56"
    fi
done
if [ -z "$bad56" ] && [ -n "$full56" ] && [ "$writers56" -ge 1 ]; then
    pass_row "56: --shard i/K lists every guard-cargo item; non-writers in exactly one shard, the $writers56 GITHUB_PATH/ENV writer(s) in all K (K=1..5)"
else
    fail_row "56: guard-cargo shard partition" "$bad56"
fi
bad57=""
for i in 1 2 3; do
    l57="$(bash "$cg" --list --shard "$i/3" guard-cargo)"
    [[ $l57 == *'Install cargo-deny'* ]] || bad57+=" shard$i"
done
if [ -z "$bad57" ]; then
    pass_row "57: the cargo-deny installer (writes GITHUB_PATH) is listed in shards 1, 2 and 3"
else
    fail_row "57: state-handing step in every shard" "missing from:$bad57"
fi
bad58=""
for r in success; do bash "$cg" guard-cargo --verdict "$r" > /dev/null 2>&1 || bad58+=" $r->red"; done
for r in failure cancelled skipped ""; do bash "$cg" guard-cargo --verdict "$r" > /dev/null 2>&1 && bad58+=" [$r]->green"; done
if [ -z "$bad58" ]; then
    pass_row "58: --verdict passes only on success (failure, cancelled, skipped, empty are red)"
else
    fail_row "58: --verdict case table" "$bad58"
fi
bad59=""
for i in 1 2 3; do
    ids59="$(bash "$cg" --list --shard "$i/3" guard-cargo 2> /dev/null | grep -v '^==' | awk '{print $1}')" || bad59+=" shard$i-rc"
    while read -r id; do [[ -z $id || $id =~ ^m[0-9]+$ ]] || bad59+=" $id"; done <<< "$ids59"
done
if [ -z "$bad59" ]; then
    pass_row "59: --list --shard lists only m<N> ids, the form --shard's run path accepts"
else
    fail_row "59: --list/--shard step-id agreement" "$bad59"
fi
# 60: the refusal itself, on a test manifest. guard-a has no -steps manifest (its id is 0), guard-b has one (m0);
# a is listed FIRST so only an exit status that survives the loop (not the last job's) shows the refusal.
t60="$(mktemp)"
cat > "$t60" <<'Y60'
jobs:
  guard-a:
    steps:
      - name: plain step
        run: "true"
  guard-w:
    steps:
      - name: writer step
        run: echo "/x" >> "$GITHUB_PATH"
  guard-b:
    steps:
      - name: stub
        run: "true"
  guard-b-steps:
    steps:
      - name: manifest step
        run: "true"
Y60
out60="$(bash "$REPO_ROOT/scripts/lib/ci_guard_steps.sh" --workflow "$t60" list --shard 1/3 guard-a guard-b 2>&1)"; rc60=$?
wout60="$(bash "$REPO_ROOT/scripts/lib/ci_guard_steps.sh" --workflow "$t60" list --shard 2/3 guard-w 2>&1)"; wrc60=$?
rm -f "${t60:?}"
[[ $wrc60 -eq 0 && $wout60 == *'writer step'* ]] || rc60=0   # a GITHUB_PATH/ENV writer with a non-m id is listed in every shard, as the run path runs it (seat B, #6286)
if [ "$rc60" -ne 0 ] && [[ $out60 == *'step id <0> is not m<N>'* ]]; then
    pass_row "60: --list --shard refuses a non-m<N> id (rc=$rc60, named), even when a later job is clean"
else
    fail_row "60: --list --shard refusal" "rc=$rc60 out=$out60"
fi

printf '%d checks, %d failed\n' "$total" "$failed"
if [ "$failed" -gt 0 ]; then
    exit 1
fi
exit 0
