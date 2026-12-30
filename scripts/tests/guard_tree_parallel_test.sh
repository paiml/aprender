#!/usr/bin/env bash
#
# guard_tree_parallel_test.sh -- the case table for guard_tree.sh's PARALLEL
# dispatcher (PMAT-1098, row 67-E3 of docs/specifications/06x-release-schedule.md).
#
# WHY THIS EXISTS
# ---------------
# `bash scripts/guard_tree.sh --no-cargo` is ONE step of the required
# `guard-tree` job and it measured 1105 s -- 18.4 of that job's 27.3 minutes --
# on run 34449608126 (PR #3074, 2026-09-10). It ran ~50 independent, mostly
# I/O- and grep-bound guards strictly one after another on a 48-core box.
# Row 67-E3 requires the whole job under the operator's 20-minute PR budget,
# so the dispatcher runs its guards concurrently.
#
# Concurrency is where a runner silently stops being a runner: output
# interleaves, a row goes missing, a worker dies before it writes its verdict
# and the summary counts one fewer check instead of one more failure. Every
# row below pins one of those, against a THROWAWAY GIT REPO -- guard_tree.sh
# derives its universe from `git ls-files 'scripts/check_*.sh'`, so a fixture
# repo with three planted guards is a complete universe and the table costs
# seconds rather than the 18 minutes the real one costs.
#
# THE ROW THAT WAS RED BEFORE THE CHANGE
# ---------------------------------------
# Row (e) is the one that discriminates a parallel dispatcher from a serial
# one, and it does it WITHOUT reading a clock: two planted guards rendezvous
# through marker files, each waiting a bounded time for the other to arrive.
# Under serial dispatch the first guard can never see the second -- it has not
# started -- so it exits 1 and the row is RED. Under concurrent dispatch both
# see each other and exit 0. No duration is asserted anywhere in this file:
# eleven wall-clock assertions have failed in a required check in this repo
# (scripts/check_no_timing_in_required.sh), and this table runs in the
# required `guard-tree` job.
#
#   bash scripts/tests/guard_tree_parallel_test.sh
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GUARD_TREE="$REPO_ROOT/scripts/guard_tree.sh"
[ -f "$GUARD_TREE" ] || { printf 'FAIL: %s missing\n' "$GUARD_TREE"; exit 1; }

fails=0
ok()  { printf 'ok    %s\n' "$*"; }
bad() { printf 'FAIL  %s\n' "$*"; fails=1; }

WORK="$(mktemp -d)" || exit 1
trap 'rm -rf "${WORK:?}"' EXIT

# new_fixture NAME -- a git repo carrying a copy of the dispatcher and nothing
# else. The caller plants scripts/check_*.sh guards, then calls commit_fixture.
new_fixture() {
    local d="$WORK/$1"
    mkdir -p "$d/scripts"
    cp "$GUARD_TREE" "$d/scripts/guard_tree.sh"
    printf '%s\n' "$d"
}

commit_fixture() {
    local d="$1"
    git -C "$d" init -q
    # hooksPath: a user-scope pre-commit hook (pmat) prints into this table's
    # output and is not part of what it measures.
    git -C "$d" -c core.hooksPath=/dev/null config core.hooksPath /dev/null
    git -C "$d" config user.email test@example.invalid
    git -C "$d" config user.name "guard_tree parallel case table"
    git -C "$d" add -A
    git -C "$d" -c commit.gpgsign=false commit -q -m fixture
}

# A planted guard that exits with $2 after printing $3. `--help` returns
# immediately and never mentions self-test: guard_tree.sh probes `--help` to
# decide whether a guard advertises a --self-test mode, and a fixture guard
# that ran its body on that probe would be counted twice.
plant_guard() {
    local path="$1" rc="$2" msg="$3"
    cat > "$path" <<EOF
#!/usr/bin/env bash
case "\${1:-}" in --help) printf 'usage: fixture guard\n'; exit 0 ;; esac
printf '%s\n' "$msg"
exit $rc
EOF
}

# ---------------------------------------------------------------------------
# Fixture A -- two passing guards and one failing one.
FA="$(new_fixture a)"
plant_guard "$FA/scripts/check_alpha.sh"   0 "alpha ran"
plant_guard "$FA/scripts/check_bravo.sh"   0 "bravo ran"
plant_guard "$FA/scripts/check_charlie.sh" 1 "charlie is the planted failure"
commit_fixture "$FA"

outA1="$(cd "$FA" && bash scripts/guard_tree.sh --no-cargo 2>&1)"; rcA1=$?
listA="$(cd "$FA" && bash scripts/guard_tree.sh --list --no-cargo 2>&1)"

# (a) the run reaches exactly the guard set --list --no-cargo advertises.
#     Derived from the run's own rows (PASS/FAIL/skipped), never from a list
#     written here: a dispatcher that dropped a guard under concurrency is
#     exactly what this row exists to catch.
run_set="$(printf '%s\n' "$outA1" \
    | sed -n -e 's/^\(PASS\|FAIL\)  \(scripts\/check_[A-Za-z0-9_.-]*\.sh\) .*/\2/p' \
             -e 's/^skipped: \(scripts\/check_[A-Za-z0-9_.-]*\.sh\) .*/\1/p' \
    | LC_ALL=C sort -u)"
list_set="$(printf '%s\n' "$listA" | grep -E '^scripts/check_' | LC_ALL=C sort -u)"
if [ "$run_set" = "$list_set" ] && [ -n "$list_set" ]; then
    ok "(a) --no-cargo reaches the same guard set --list --no-cargo advertises"
else
    bad "(a) run set [$(tr '\n' ' ' <<< "$run_set")] != list set [$(tr '\n' ' ' <<< "$list_set")]"
fi

# (b) the planted failure turns the run RED and is NAMED.
if [ "$rcA1" -ne 0 ] \
   && grep -q '^FAIL  scripts/check_charlie.sh \[run\]$' <<< "$outA1" \
   && grep -q 'charlie is the planted failure' <<< "$outA1"; then
    ok "(b) a planted failing guard turns the run RED and names it"
else
    bad "(b) rc=$rcA1, and the FAIL row / its captured output was not found"
fi

# (c) the planted passing guards are COUNTED -- a runner that silently
#     dropped them would still be red from (b).
if grep -q '^3 checks, 1 failed$' <<< "$outA1" \
   && grep -q '^PASS  scripts/check_alpha.sh \[run\]$' <<< "$outA1" \
   && grep -q '^PASS  scripts/check_bravo.sh \[run\]$' <<< "$outA1"; then
    ok "(c) the passing guards are counted: 3 checks, 1 failed"
else
    bad "(c) summary/PASS rows wrong: $(grep -E 'checks, [0-9]+ failed' <<< "$outA1")"
fi

# (d) two runs of the same fixture produce byte-identical output. Concurrency
#     must not reorder or interleave rows; the per-guard output is captured to
#     its own file and printed in universe order afterwards.
# The `slowest:` rows are wall-clock timing (1s vs 0s between runs); the
# determinism guarded here is the verdict/rows, so only those lines are dropped.
outA2="$(cd "$FA" && bash scripts/guard_tree.sh --no-cargo 2>&1)"
outA1_nt="$(grep -v '^slowest: ' <<< "$outA1")"
outA2_nt="$(grep -v '^slowest: ' <<< "$outA2")"
if [ "$outA1_nt" = "$outA2_nt" ]; then
    ok "(d) output ordering is deterministic across two runs"
else
    bad "(d) two runs differ:"
    diff <(printf '%s\n' "$outA1_nt") <(printf '%s\n' "$outA2_nt") | sed 's/^/      | /'
fi

# ---------------------------------------------------------------------------
# Fixture B -- the concurrency row. Two guards that can only both succeed if
# they run at the same time. No clock is asserted: the verdict is "did the
# peer arrive", and the bounded wait exists only so a serial dispatcher fails
# in ~20 s instead of hanging.
FB="$(new_fixture b)"
cat > "$FB/scripts/check_rendezvous_one.sh" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in --help) printf 'usage: fixture guard\n'; exit 0 ;; esac
d="${GUARD_RENDEZVOUS_DIR:?GUARD_RENDEZVOUS_DIR unset}"
: > "$d/one"
i=0
while [ "$i" -lt 200 ]; do
    [ -e "$d/two" ] && { printf 'one: peer arrived\n'; exit 0; }
    sleep 0.1; i=$((i + 1))
done
printf 'one: peer never arrived -- this dispatcher is serial\n'
exit 1
EOF
cat > "$FB/scripts/check_rendezvous_two.sh" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in --help) printf 'usage: fixture guard\n'; exit 0 ;; esac
d="${GUARD_RENDEZVOUS_DIR:?GUARD_RENDEZVOUS_DIR unset}"
: > "$d/two"
i=0
while [ "$i" -lt 200 ]; do
    [ -e "$d/one" ] && { printf 'two: peer arrived\n'; exit 0; }
    sleep 0.1; i=$((i + 1))
done
printf 'two: peer never arrived -- this dispatcher is serial\n'
exit 1
EOF
commit_fixture "$FB"

RV="$WORK/rendezvous"; mkdir -p "$RV"
outB="$(cd "$FB" && GUARD_RENDEZVOUS_DIR="$RV" bash scripts/guard_tree.sh --no-cargo 2>&1)"; rcB=$?
if [ "$rcB" -eq 0 ] && grep -q '^2 checks, 0 failed$' <<< "$outB"; then
    ok "(e) guards run CONCURRENTLY -- two rendezvous guards both see their peer"
else
    bad "(e) rc=$rcB -- the guards did not overlap (serial dispatch):"
    printf '%s\n' "$outB" | sed 's/^/      | /'
fi

# ---------------------------------------------------------------------------
# Fixture C -- fail-closed. A guard whose process dies without ever reporting
# a verdict (SIGKILL: no exit status a `set -e` could read, no output) is a
# FAILURE, never a skip and never a missing row. A parallel runner that reads
# each worker's verdict from a file gets this wrong by omission, which is the
# quiet way a required check stops being one.
FC="$(new_fixture c)"
plant_guard "$FC/scripts/check_alpha.sh" 0 "alpha ran"
cat > "$FC/scripts/check_selfkill.sh" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in --help) printf 'usage: fixture guard\n'; exit 0 ;; esac
kill -9 $$
EOF
commit_fixture "$FC"

outC="$(cd "$FC" && bash scripts/guard_tree.sh --no-cargo 2>&1)"; rcC=$?
if [ "$rcC" -ne 0 ] \
   && grep -q '^2 checks, 1 failed$' <<< "$outC" \
   && grep -q '^FAIL  scripts/check_selfkill.sh \[run\]$' <<< "$outC" \
   && grep -q '^PASS  scripts/check_alpha.sh \[run\]$' <<< "$outC"; then
    ok "(f) a guard that dies without a verdict is a FAILURE, not a missing row"
else
    bad "(f) rc=$rcC -- fail-closed row wrong:"
    printf '%s\n' "$outC" | sed 's/^/      | /'
fi

# ---------------------------------------------------------------------------
# Fixture H -- a hung guard is NAMED (0.71 row 25). Rows print only after the
# pool finishes, so one guard that never returned kept the step silent until
# the job deadline (3469 s, 3572 s) and the log never said which guard it was.
# check_hang.sh outlives the 4 s per-check budget by a wide margin and would
# PASS if it were allowed to finish, so only the timeout can make it a FAIL:
# no duration is asserted, only which of the two outcomes happened.
FH="$(new_fixture h)"
plant_guard "$FH/scripts/check_alpha.sh" 0 "alpha ran"
cat > "$FH/scripts/check_hang.sh" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in --help) printf 'usage: fixture guard\n'; exit 0 ;; esac
printf 'hang: started\n'
sleep 20
exit 0
EOF
commit_fixture "$FH"
outH="$(cd "$FH" && GUARD_TREE_GUARD_TIMEOUT=4 GUARD_TREE_HEARTBEAT=1 bash scripts/guard_tree.sh --no-cargo 2>&1)"; rcH=$?
if [ "$rcH" -ne 0 ] \
   && grep -q '^2 checks, 1 failed$' <<< "$outH" \
   && grep -q '^FAIL  scripts/check_hang.sh \[run\]$' <<< "$outH" \
   && grep -q 'TIMEOUT -- scripts/check_hang.sh \[run\] was still running after 4s' <<< "$outH" \
   && grep -q 'hang: started' <<< "$outH" \
   && grep -q '^PASS  scripts/check_alpha.sh \[run\]$' <<< "$outH"; then
    ok "(g) a guard past GUARD_TREE_GUARD_TIMEOUT is killed, FAILED and named with its output"
else
    bad "(g) rc=$rcH -- hung-guard row wrong:"
    printf '%s\n' "$outH" | sed 's/^/      | /'
fi
if grep -q '^guard_tree: still running: scripts/check_hang.sh \[run\] ([0-9]*s)$' <<< "$outH"; then
    ok "(h) the heartbeat names the check still running, while it runs"
else
    bad "(h) no 'still running' line named check_hang.sh:"
    printf '%s\n' "$outH" | sed 's/^/      | /'
fi
# (i) the mutant: the same dispatcher with the per-check timeout removed lets
#     the hung guard run to its end and PASS -- so row (g) can fail.
sed 's/timeout -k 30 "\$GUARD_TREE_GUARD_TIMEOUT" //' "$GUARD_TREE" > "$FH/scripts/guard_tree.sh"
if cmp -s "$GUARD_TREE" "$FH/scripts/guard_tree.sh"; then
    bad "(i) the mutation did not apply -- the timeout wrapper is not where this row expects it"
else
    outHm="$(cd "$FH" && GUARD_TREE_GUARD_TIMEOUT=4 GUARD_TREE_HEARTBEAT=1 bash scripts/guard_tree.sh --no-cargo 2>&1)"; rcHm=$?
    if [ "$rcHm" -eq 0 ] && ! grep -q 'TIMEOUT' <<< "$outHm"; then
        ok "(i) mutant without the timeout waits the hang out and goes green -- row (g) can fail"
    else
        bad "(i) mutant rc=$rcHm -- it still reported a timeout, so row (g) proves nothing"
    fi
fi

# ---------------------------------------------------------------------------
# Fixture K -- longest first. With ONE place the pool starts guards in the
# order of its list, so the order the guards write down is the start order.
# No clock is asserted.
FK="$(new_fixture k)"
for g in a_quick b_plain z_slow; do
    cat > "$FK/scripts/check_$g.sh" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in --help) printf 'usage: fixture guard\n'; exit 0 ;; esac
basename "$0" >> "${ORDER_FILE:?}"
EOF
done
commit_fixture "$FK"
mkdir -p "$FK/ci"
start_order() { # start_order TABLE: runs the fixture with that table -> order, outK, rcK
    printf '%b' "$1" > "$FK/ci/guard-costs.tsv"
    : > "$WORK/order"
    outK="$(cd "$FK" && ORDER_FILE="$WORK/order" GUARD_TREE_JOBS=1 bash scripts/guard_tree.sh --no-cargo 2>&1)"; rcK=$?
    order="$(tr '\n' ' ' < "$WORK/order")"
}
table='# seconds\nscripts/check_z_slow.sh\t500\nscripts/check_a_quick.sh\t1\n'

# (j) the slow guard at the end of the alphabet starts first; the guard without
#     a row still runs, ahead of the 1 s one; the rows print in the old order.
start_order "$table"
printed="$(sed -n 's/^PASS  scripts\/\(check_[a-z_]*\.sh\) .*/\1/p' <<< "$outK" | tr '\n' ' ')"
if [ "$rcK" -eq 0 ] && [ "$order" = "check_z_slow.sh check_b_plain.sh check_a_quick.sh " ] \
   && [ "$printed" = "check_a_quick.sh check_b_plain.sh check_z_slow.sh " ] \
   && grep -q '^3 checks, 0 failed$' <<< "$outK"; then
    ok "(j) longest first: a slow guard starts first, one without a row runs, the output keeps its order"
else
    bad "(j) rc=$rcK start order [$order] printed [$printed]"
fi

# (k) a row for a file that is gone changes nothing.
start_order "${table}scripts/check_gone.sh\t900\n"
if [ "$rcK" -eq 0 ] && [ "$order" = "check_z_slow.sh check_b_plain.sh check_a_quick.sh " ] \
   && grep -q '^3 checks, 0 failed$' <<< "$outK"; then
    ok "(k) a row for a file that is gone changes nothing"
else
    bad "(k) rc=$rcK start order [$order]"
fi

# (l) a broken table gives the order of names, and says so.
start_order 'scripts/check_z_slow.sh\tslow\n'
if [ "$rcK" -eq 0 ] && [ "$order" = "check_a_quick.sh check_b_plain.sh check_z_slow.sh " ] \
   && grep -q 'guard-costs.tsv is broken' <<< "$outK" \
   && grep -q '^3 checks, 0 failed$' <<< "$outK"; then
    ok "(l) a broken table falls back to the order of names and says so"
else
    bad "(l) rc=$rcK start order [$order]"
    printf '%s\n' "$outK" | sed 's/^/      | /'
fi

# (m) the mutant: a sorted list that lost a line is refused, so a fault in the
#     sorting cannot leave a guard out.
sed 's/| cut -f3- >/| cut -f3- | sed 1d >/' "$GUARD_TREE" > "$FK/scripts/guard_tree.sh"
if cmp -s "$GUARD_TREE" "$FK/scripts/guard_tree.sh"; then
    bad "(m) the mutation did not apply -- the sort is not where this row expects it"
else
    start_order "$table"
    if [ "$rcK" -ne 0 ] && [ -z "$order" ] && grep -q '^FAIL  guard_tree \[order\]$' <<< "$outK"; then
        ok "(m) a sorted list that lost a line is refused before any guard starts"
    else
        bad "(m) rc=$rcK start order [$order] -- a lost line was not refused"
    fi
fi

# ---------------------------------------------------------------------------
if [ "$fails" -ne 0 ]; then
    printf '\nGUARD_TREE PARALLEL CASE TABLE FAILED\n'
    exit 1
fi
printf '\nGUARD_TREE PARALLEL CASE TABLE PASSED (13/13)\n'
exit 0
