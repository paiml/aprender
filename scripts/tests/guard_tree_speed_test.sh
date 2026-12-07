#!/usr/bin/env bash
# guard_tree_speed_test.sh -- TDD acceptance and anti-swallow proofs for the
# guard_tree speed optimizations (check_review_tier, check_ladder_cells_producer,
# falsify_promote_nightly, check_ci_push_reuse).
#
# Asserts:
#   1. check_review_tier.sh --help advertises --self-test on stdout, and bare
#      invocation runs the FULL 33-check proof (real table + 17 code mutants +
#      control + 12 table mutants + 2 surface-scan checks) with zero weakened checks.
#      CHECK_REVIEW_TIER_JOBS=00 / 000 (all-zero) is refused, never an endless wait_slot.
#   2. review_tier.sh --classify - classifies a batch of paths on stdin and
#      agrees with single-path --classify, refuses empty stdin (exit != 0),
#      and classifies a trailing path lacking a newline.
#   3. Planted-mutant RED proof on check_review_tier.sh --self-test: a surviving
#      mutant STILL exits 1 under parallel execution (never swallowed).
#   4. Planted-mutant RED proof on check_ladder_cells_producer.sh: a surviving
#      mutant exits 1, a mutant whose killer hint points to a passing case is
#      STILL killed by the remaining cases, an unknown hint fails closed (never
#      reported as killed), and mutant SEQ dirs never collide with real cases.
#   5. Planted-mutant RED proof on falsify_promote_nightly.sh: a mutated
#      promote_nightly.sh (missing a CHK rule) STILL exits 1 via a BROKE row
#      under parallel fixture groups; PROMOTE_FALSIFY_JOBS=00 is refused in both
#      table() and mutants(); a fixture group that dies before writing its counts
#      fails closed ("BROKE group #N (...) left no verdict").
#   6. Planted-mutant RED proof on check_ci_push_reuse.sh: a mutated subject
#      still turns the bare table RED, PUSH_REUSE_FIRST_SECTION actually rotates
#      section order (non-vacuous D-first/P-first controls), and a surviving
#      mutant still turns --self-test RED even with rotated section ordering.
#      A parallel section that leaves no verdict in the bare run, a --self-test base
#      table or control that writes no verdict, and PUSH_REUSE_JOBS=00 all fail closed.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 2
cd "$REPO_ROOT" || exit 2

TMP="$(mktemp -d)" || exit 2
trap 'rm -rf -- "${TMP:?}"' EXIT

pass=0
fail=0
ok()  { pass=$((pass + 1)); printf 'PASS  %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf 'FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '      | %s\n' "$2"; }

# 1. check_review_tier.sh: --help advertises --self-test on stdout; bare run executes full 33-check proof
help_out="$(bash scripts/check_review_tier.sh --help)"
help_rc=$?
if [ "$help_rc" -eq 0 ] && grep -q -- '--self-test' <<<"$help_out"; then
    ok "1a: check_review_tier.sh --help exits 0 and advertises --self-test on stdout"
else
    bad "1a: check_review_tier.sh --help exits 0 and advertises --self-test on stdout" "rc=$help_rc stdout=$help_out"
fi

bare_out="$(CHECK_REVIEW_TIER_JOBS=4 timeout 120 bash scripts/check_review_tier.sh 2>&1)"
bare_rc=$?
n_bare_mut="$(grep -cE '^ok    (table )?mutant ' <<<"$bare_out" || true)"
n_bare_ok="$(grep -c '^ok    ' <<<"$bare_out" || true)"
if [ "$bare_rc" -eq 0 ] && [ "$n_bare_mut" -eq 29 ] && [ "$n_bare_ok" -eq 33 ]; then
    ok "1b: check_review_tier.sh bare invocation runs full 33-check proof (29 mutants + control + real table + 2 surface checks)"
else
    bad "1b: check_review_tier.sh bare invocation runs full 33-check proof" "rc=$bare_rc ok=$n_bare_ok mutants=$n_bare_mut"
fi

# 1c. check_review_tier.sh: an all-zero CHECK_REVIEW_TIER_JOBS (00, 000) MUST be refused (rc 2), never
#     accepted and left spinning in wait_slot (a timeout here, rc 124, is the defect).
for zj in 00 000; do
    zj_out="$(CHECK_REVIEW_TIER_JOBS="$zj" timeout 30 bash scripts/check_review_tier.sh 2>&1)"
    zj_rc=$?
    if [ "$zj_rc" -eq 2 ] && grep -q "CHECK_REVIEW_TIER_JOBS='$zj' is not a positive integer" <<<"$zj_out"; then
        ok "1c-$zj: check_review_tier.sh refuses CHECK_REVIEW_TIER_JOBS=$zj (rc=$zj_rc)"
    else
        bad "1c-$zj: check_review_tier.sh refuses CHECK_REVIEW_TIER_JOBS=$zj" "rc=$zj_rc tail=$(tail -3 <<<"$zj_out" | tr '\n' '|')"
    fi
done

# 2. review_tier.sh --classify - batch mode matches single-path, refuses empty stdin, handles no trailing newline
batch_in=$'scripts/guard_tree.sh\ndocs/a.md\n.github/workflows/ci.yml\ncrates/aprender-core/src/lib.rs\n'
batch_out="$(printf '%s' "$batch_in" | bash scripts/review_tier.sh --classify - 2>&1)"
batch_rc=$?
want_batch="$(printf 'sensitive\tscripts/guard_tree.sh\nother\tdocs/a.md\nsensitive\t.github/workflows/ci.yml\nother\tcrates/aprender-core/src/lib.rs')"
if [ "$batch_rc" -eq 0 ] && [ "$batch_out" = "$want_batch" ]; then
    ok "2a: review_tier.sh --classify - batch mode matches single-path classification"
else
    bad "2a: review_tier.sh --classify - batch mode" "rc=$batch_rc got=[$(tr '\n' '|' <<<"$batch_out")]"
fi

empty_out="$(bash scripts/review_tier.sh --classify - </dev/null 2>&1)"
empty_rc=$?
if [ "$empty_rc" -ne 0 ]; then
    ok "2b: review_tier.sh --classify - refuses empty stdin (rc=$empty_rc)"
else
    bad "2b: review_tier.sh --classify - refuses empty stdin" "rc=$empty_rc out=$empty_out"
fi

nonl_out="$(printf 'scripts/guard_tree.sh' | bash scripts/review_tier.sh --classify - 2>&1)"
nonl_rc=$?
want_nonl="$(printf 'sensitive\tscripts/guard_tree.sh')"
if [ "$nonl_rc" -eq 0 ] && [ "$nonl_out" = "$want_nonl" ]; then
    ok "2c: review_tier.sh --classify - classifies trailing path without newline"
else
    bad "2c: review_tier.sh --classify - trailing path without newline" "rc=$nonl_rc got=[$nonl_out]"
fi

# 3. check_review_tier.sh --self-test: planted surviving mutant alongside a real
#    killed mutant MUST exit 1 under parallel execution (never swallowed by a passing sibling).
sed 's|^mutant highest-wins .*|mutant highest-wins '\''s/^# review_tier.sh/# MUTATED review_tier.sh/'\''|' \
    scripts/check_review_tier.sh \
    | awk '/^(mutant|tmutant) / && !/^mutant (highest-wins|comment-only) / { next } { print }' \
    > "$TMP/check_review_tier_surv.sh"
if ! grep -q '# MUTATED review_tier.sh' "$TMP/check_review_tier_surv.sh"; then
    bad "3: planted survivor mutant for check_review_tier.sh applied" "sed did not match"
else
    surv_out="$(CHECK_REVIEW_TIER_JOBS=2 bash "$TMP/check_review_tier_surv.sh" --self-test 2>&1)"
    surv_rc=$?
    if [ "$surv_rc" -ne 0 ] && grep -q 'FAIL  mutant highest-wins survived' <<<"$surv_out" && grep -q 'ok    mutant comment-only turns the table red' <<<"$surv_out"; then
        ok "3: check_review_tier.sh --self-test turns RED (rc=$surv_rc) on a surviving mutant alongside a passing sibling"
    else
        bad "3: check_review_tier.sh --self-test catches surviving mutant" "rc=$surv_rc tail=$(tail -5 <<<"$surv_out" | tr '\n' '|')"
    fi
fi

# 3b. check_review_tier.sh: a job killed after partial output (before writing its verdict) MUST turn RED (never pass)
awk '
    /^(mutant|tmutant) / && !/^mutant highest-wins / { next }
    /if cmp -s "\$SRC" "\$d\/m.sh"; then/ {
        print "    echo \"partial output before kill\""
        print "    kill -9 \"$BASHPID\""
    }
    { print }
' scripts/check_review_tier.sh > "$TMP/check_review_tier_kill.sh"
if ! grep -q 'partial output before kill' "$TMP/check_review_tier_kill.sh"; then
    bad "3b: partial-output kill fixture for check_review_tier.sh applied" "awk did not match"
else
    kill_out="$(CHECK_REVIEW_TIER_JOBS=2 bash "$TMP/check_review_tier_kill.sh" --self-test 2>&1)"
    kill_rc=$?
    if [ "$kill_rc" -ne 0 ] && grep -q 'partial output before kill' <<<"$kill_out" && grep -q 'left no exit status' <<<"$kill_out"; then
        ok "3b: check_review_tier.sh --self-test fails closed (rc=$kill_rc) when a job dies after partial output"
    else
        bad "3b: check_review_tier.sh fails closed on killed job after partial output" "rc=$kill_rc tail=$(tail -5 <<<"$kill_out" | tr '\n' '|')"
    fi
fi

# 4. check_ladder_cells_producer.sh: planted survivor MUST fail, AND wrong-hint mutant MUST still be killed
if grep -q 'run_named_case' scripts/check_ladder_cells_producer.sh; then
    # 4a: planted survivor (comment mutation in model_ladder_cells_produce.py)
    sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" \
        -e 's|^mutant needle .*|mutant needle '\''s/"""The PRODUCER/"""MUTATED PRODUCER/'\'' noneedle|' \
        scripts/check_ladder_cells_producer.sh \
        | awk '/^mutant / && !/^mutant needle / { next } { print }' > "$TMP/ladder_surv_1.sh"
    ls_out="$(MUTANT_JOBS=4 bash "$TMP/ladder_surv_1.sh" 2>&1)"
    ls_rc=$?
    if [ "$ls_rc" -ne 0 ] && grep -q 'FAIL  mutant needle SURVIVED every case' <<<"$ls_out"; then
        ok "4a: check_ladder_cells_producer.sh turns RED (rc=$ls_rc) when a mutant survives all 15 cases"
    else
        bad "4a: check_ladder_cells_producer.sh catches surviving mutant" "rc=$ls_rc tail=$(tail -5 <<<"$ls_out" | tr '\n' '|')"
    fi

    # 4b: wrong-hint test: point `needle` mutant's hint at `enrich` (which PASSES on needle!) -> must fall through and still be killed by `noneedle`
    sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" \
        -e 's|^mutant needle \(.*\) noneedle$|mutant needle \1 enrich|' \
        scripts/check_ladder_cells_producer.sh \
        | awk '/^mutant / && !/^mutant needle / { next } { print }' > "$TMP/ladder_wronghint_1.sh"
    if ! grep -q '^mutant needle .* enrich$' "$TMP/ladder_wronghint_1.sh"; then
        bad "4b: wrong-hint sed applied for check_ladder_cells_producer.sh" "sed did not repoint needle hint to enrich"
    else
        lh_out="$(MUTANT_JOBS=4 bash "$TMP/ladder_wronghint_1.sh" 2>&1)"
        lh_rc=$?
        if [ "$lh_rc" -eq 0 ] && grep -q 'ok    mutant needle killed by: noneedle:' <<<"$lh_out"; then
            ok "4b: check_ladder_cells_producer.sh falls through a passing hint and still kills mutant via remaining cases"
        else
            bad "4b: check_ladder_cells_producer.sh wrong-hint fallthrough" "rc=$lh_rc tail=$(tail -5 <<<"$lh_out" | tr '\n' '|')"
        fi
    fi

    # 4c: unknown/typo hint MUST fail closed (never report a surviving mutant as killed by 'unknown case')
    sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" \
        -e 's|^mutant needle .*|mutant needle '\''s/"""The PRODUCER/"""MUTATED PRODUCER/'\'' bogus-case|' \
        scripts/check_ladder_cells_producer.sh \
        | awk '/^mutant / && !/^mutant needle / { next } { print }' > "$TMP/ladder_badhint_1.sh"
    lb_out="$(MUTANT_JOBS=4 bash "$TMP/ladder_badhint_1.sh" 2>&1)"
    lb_rc=$?
    if [ "$lb_rc" -ne 0 ] && grep -q 'FAIL  mutant needle has unknown hint' <<<"$lb_out" && ! grep -q 'ok    mutant needle killed by:' <<<"$lb_out"; then
        ok "4c: check_ladder_cells_producer.sh fails closed (rc=$lb_rc) on an unknown mutant hint"
    else
        bad "4c: check_ladder_cells_producer.sh rejects unknown mutant hint" "rc=$lb_rc tail=$(tail -5 <<<"$lb_out" | tr '\n' '|')"
    fi

    # 4d: real-case SEQ (case #10 only-model -> rc.1001) and mutant #1 SEQ must NEVER collide under mkdir (no -p)
    sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" \
        -e 's|mkdir -p "\$d"|mkdir "$d"|g' \
        scripts/check_ladder_cells_producer.sh \
        | awk '/^mutant / && !/^mutant only-vacuity / { next } { print }' > "$TMP/ladder_seq_1.sh"
    lq_out="$(MUTANT_JOBS=4 bash "$TMP/ladder_seq_1.sh" 2>&1)"
    lq_rc=$?
    if [ "$lq_rc" -eq 0 ] && grep -q 'ok    mutant only-vacuity killed by: only-rung:' <<<"$lq_out"; then
        ok "4d: check_ladder_cells_producer.sh keeps real-case and mutant SEQ directories disjoint"
    else
        bad "4d: check_ladder_cells_producer.sh disjoint real-case and mutant SEQ" "rc=$lq_rc tail=$(tail -5 <<<"$lq_out" | tr '\n' '|')"
    fi

    # 4e: cases_parallel: a real case killed after partial output MUST fail closed (never r=0)
    sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" scripts/check_ladder_cells_producer.sh \
        | awk '
            /^mutant / { next }
            /SEQ=\$\(\(idx \* 100\)\)/ {
                print
                print "      if [ \"$cname\" = good ]; then echo \"partial case output before kill\"; kill -9 \"$BASHPID\"; fi"
                next
            }
            { print }
        ' > "$TMP/ladder_case_kill.sh"
    if ! grep -q 'partial case output before kill' "$TMP/ladder_case_kill.sh"; then
        bad "4e: partial-output kill fixture for check_ladder_cells_producer cases_parallel applied" "awk did not match"
    else
        lck_out="$(MUTANT_JOBS=4 bash "$TMP/ladder_case_kill.sh" 2>&1)"
        lck_rc=$?
        if [ "$lck_rc" -ne 0 ] && grep -q 'partial case output before kill' <<<"$lck_out" && grep -q 'left no exit status' <<<"$lck_out"; then
            ok "4e: check_ladder_cells_producer.sh cases_parallel fails closed (rc=$lck_rc) when a case dies after partial output"
        else
            bad "4e: check_ladder_cells_producer.sh cases_parallel fails closed on killed case" "rc=$lck_rc tail=$(tail -5 <<<"$lck_out" | tr '\n' '|')"
        fi
    fi

    # 4f: mutant(): a mutant job killed after partial output MUST fail closed (never bad=0)
    sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" scripts/check_ladder_cells_producer.sh \
        | awk '
            /^mutant / && !/^mutant needle / { next }
            /mkdir -p "\$md"/ {
                print
                print "    echo \"partial mutant output before kill\""
                print "    kill -9 \"$BASHPID\""
                next
            }
            { print }
        ' > "$TMP/ladder_mut_kill.sh"
    if ! grep -q 'partial mutant output before kill' "$TMP/ladder_mut_kill.sh"; then
        bad "4f: partial-output kill fixture for check_ladder_cells_producer mutant() applied" "awk did not match"
    else
        lmk_out="$(MUTANT_JOBS=4 bash "$TMP/ladder_mut_kill.sh" 2>&1)"
        lmk_rc=$?
        if [ "$lmk_rc" -ne 0 ] && grep -q 'partial mutant output before kill' <<<"$lmk_out" && grep -q 'left no exit status' <<<"$lmk_out"; then
            ok "4f: check_ladder_cells_producer.sh mutant() fails closed (rc=$lmk_rc) when a mutant dies after partial output"
        else
            bad "4f: check_ladder_cells_producer.sh mutant() fails closed on killed mutant" "rc=$lmk_rc tail=$(tail -5 <<<"$lmk_out" | tr '\n' '|')"
        fi
    fi
else
    bad "4: check_ladder_cells_producer.sh exposes run_named_case for parallel/hint-first execution" "run_named_case not found"
fi

# 5. falsify_promote_nightly.sh: planted broken promote_nightly.sh MUST turn RED under parallel groups
sed 's/^\([[:space:]]*\)[^#]*# CHK:version$/\1: # dropped CHK:version/' \
    scripts/release/promote_nightly.sh > "$TMP/promote_broken.sh"
if cmp -s scripts/release/promote_nightly.sh "$TMP/promote_broken.sh"; then
    bad "5: planted mutant for promote_nightly.sh applied" "sed did not match CHK:version"
else
    pn_out="$(PROMOTE_FALSIFY_JOBS=4 PROMOTE_SCRIPT="$TMP/promote_broken.sh" bash scripts/release/falsify_promote_nightly.sh 2>&1)"
    pn_rc=$?
    if [ "$pn_rc" -ne 0 ] && grep -q '^  BROKE ' <<<"$pn_out" && ! grep -q 'left no verdict' <<<"$pn_out"; then
        ok "5: falsify_promote_nightly.sh turns RED (rc=$pn_rc) via failing BROKE row on broken promote_nightly.sh under parallel groups"
    else
        bad "5: falsify_promote_nightly.sh catches broken promote_nightly.sh" "rc=$pn_rc tail=$(tail -5 <<<"$pn_out" | tr '\n' '|')"
    fi
fi

# 5b. falsify_promote_nightly.sh mutants(): a mutant job killed after partial output MUST fail closed (never bad=0)
awk -v root="$REPO_ROOT" '
    /^HERE=/ { print "HERE=\"" root "/scripts/release\""; next }
    /^    names=\$\(grep -o/ { print "    names=\"version\""; next }
    /mut="\$TMP\/mutant-\$m\.sh"/ {
        print
        print "            echo \"partial promote mutant output before kill\""
        print "            kill -9 \"$BASHPID\""
        next
    }
    /^    --mutants\) run_table && mutants ;;/ { print "    --mutants) mutants ;;"; next }
    { print }
' scripts/release/falsify_promote_nightly.sh > "$TMP/falsify_promote_kill.sh"
if ! grep -q 'partial promote mutant output before kill' "$TMP/falsify_promote_kill.sh"; then
    bad "5b: partial-output kill fixture for falsify_promote_nightly.sh mutants() applied" "awk did not match"
else
    pmk_out="$(PROMOTE_FALSIFY_JOBS=2 bash "$TMP/falsify_promote_kill.sh" --mutants 2>&1)"
    pmk_rc=$?
    if [ "$pmk_rc" -ne 0 ] && grep -q 'partial promote mutant output before kill' <<<"$pmk_out" && grep -q 'left no exit status' <<<"$pmk_out"; then
        ok "5b: falsify_promote_nightly.sh mutants() fails closed (rc=$pmk_rc) when a mutant job dies after partial output"
    else
        bad "5b: falsify_promote_nightly.sh mutants() fails closed on killed mutant" "rc=$pmk_rc tail=$(tail -5 <<<"$pmk_out" | tr '\n' '|')"
    fi
fi

# 5c. falsify_promote_nightly.sh table(): PROMOTE_FALSIFY_JOBS=00 MUST be refused as not a positive integer
#     (rc != 0, never a timeout from an endless slot wait).
pz_out="$(PROMOTE_FALSIFY_JOBS=00 timeout 60 bash scripts/release/falsify_promote_nightly.sh 2>&1)"
pz_rc=$?
if [ "$pz_rc" -ne 0 ] && [ "$pz_rc" -ne 124 ] && grep -q "PROMOTE_FALSIFY_JOBS='00' is not a positive integer" <<<"$pz_out"; then
    ok "5c: falsify_promote_nightly.sh table() refuses PROMOTE_FALSIFY_JOBS=00 (rc=$pz_rc)"
else
    bad "5c: falsify_promote_nightly.sh table() refuses PROMOTE_FALSIFY_JOBS=00" "rc=$pz_rc tail=$(tail -3 <<<"$pz_out" | tr '\n' '|')"
fi

# 5d. falsify_promote_nightly.sh mutants(): PROMOTE_FALSIFY_JOBS=00 MUST be refused (rc 2) on its own
#     (--mutants rewired to skip run_table, so mutants() validation is what is exercised).
awk -v root="$REPO_ROOT" '
    /^HERE=/ { print "HERE=\"" root "/scripts/release\""; next }
    /^    --mutants\) run_table && mutants ;;/ { print "    --mutants) mutants ;;"; next }
    { print }
' scripts/release/falsify_promote_nightly.sh > "$TMP/falsify_promote_mutonly.sh"
if ! grep -q '^    --mutants) mutants ;;' "$TMP/falsify_promote_mutonly.sh"; then
    bad "5d: mutants-only fixture for falsify_promote_nightly.sh applied" "awk did not match"
else
    pmz_out="$(PROMOTE_FALSIFY_JOBS=00 timeout 60 bash "$TMP/falsify_promote_mutonly.sh" --mutants 2>&1)"
    pmz_rc=$?
    if [ "$pmz_rc" -eq 2 ] && grep -q "PROMOTE_FALSIFY_JOBS='00' is not a positive integer" <<<"$pmz_out"; then
        ok "5d: falsify_promote_nightly.sh mutants() refuses PROMOTE_FALSIFY_JOBS=00 (rc=$pmz_rc)"
    else
        bad "5d: falsify_promote_nightly.sh mutants() refuses PROMOTE_FALSIFY_JOBS=00" "rc=$pmz_rc tail=$(tail -3 <<<"$pmz_out" | tr '\n' '|')"
    fi
fi

# 5e. falsify_promote_nightly.sh table(): a parallel fixture group that dies after its rows (before writing
#     its counts file) MUST fail closed via the BROKE "left no verdict" row -- and that row is the ONLY failure.
awk -v root="$REPO_ROOT" '
    /^HERE=/ { print "HERE=\"" root "/scripts/release\""; next }
    /^            "\$fn"$/ {
        print
        print "            if [ \"$fn\" = grp_dupkeys ]; then echo \"partial group output before kill\"; kill -9 \"$BASHPID\"; fi"
        next
    }
    { print }
' scripts/release/falsify_promote_nightly.sh > "$TMP/falsify_promote_grpkill.sh"
if ! grep -q 'partial group output before kill' "$TMP/falsify_promote_grpkill.sh"; then
    bad "5e: group-kill fixture for falsify_promote_nightly.sh table() applied" "awk did not match"
else
    pgk_out="$(PROMOTE_FALSIFY_JOBS=4 timeout 900 bash "$TMP/falsify_promote_grpkill.sh" 2>&1)"
    pgk_rc=$?
    if [ "$pgk_rc" -ne 0 ] && [ "$pgk_rc" -ne 124 ] \
        && grep -q 'partial group output before kill' <<<"$pgk_out" \
        && grep -q '^  BROKE group #10 (grp_dupkeys) left no verdict$' <<<"$pgk_out" \
        && grep -qE '^falsify_promote_nightly: [0-9]+ rows held, 1 broke$' <<<"$pgk_out"; then
        ok "5e: falsify_promote_nightly.sh table() fails closed (rc=$pgk_rc) when a fixture group leaves no counts"
    else
        bad "5e: falsify_promote_nightly.sh table() fails closed on a group with no counts" "rc=$pgk_rc tail=$(tail -5 <<<"$pgk_out" | tr '\n' '|')"
    fi
fi

# 6. check_ci_push_reuse.sh: planted mutant turns bare table RED, and rotated-section check catches wrong-section failure
grep -v '# R-PUSHMAIN$' scripts/ci_mg_reuse.sh > "$TMP/ci_mg_reuse_broken.sh"
pr_out="$(PUSH_REUSE_MG="$TMP/ci_mg_reuse_broken.sh" bash scripts/check_ci_push_reuse.sh 2>&1)"
pr_rc=$?
if [ "$pr_rc" -ne 0 ] && grep -q 'FAIL' <<<"$pr_out"; then
    ok "6a: check_ci_push_reuse.sh bare table turns RED (rc=$pr_rc) on broken ci_mg_reuse.sh"
else
    bad "6a: check_ci_push_reuse.sh catches broken ci_mg_reuse.sh" "rc=$pr_rc tail=$(tail -5 <<<"$pr_out" | tr '\n' '|')"
fi

# 6b: rotated-section fallthrough: start at rotated section D (not default L) for a ci_mg_reuse.sh defect -> must still reach P and turn RED; and D/P controls pass unmutated
pr2_out="$(PUSH_REUSE_FIRST_SECTION=D PUSH_REUSE_FAIL_FAST=1 PUSH_REUSE_MG="$TMP/ci_mg_reuse_broken.sh" bash scripts/check_ci_push_reuse.sh 2>&1)"
pr2_rc=$?
if [ "$pr2_rc" -ne 0 ] && grep -q 'FAIL' <<<"$pr2_out"; then
    ok "6b: check_ci_push_reuse.sh rotated-section D fallthrough catches P-section defect (rc=$pr2_rc)"
else
    bad "6b: check_ci_push_reuse.sh rotated-section D fallthrough" "rc=$pr2_rc tail=$(tail -5 <<<"$pr2_out" | tr '\n' '|')"
fi

# 6c: rotated-order control greenness (D-first and P-first both pass AND actually start with D0 / P1)
for sec in D P; do
    ctrl_out="$(PUSH_REUSE_FIRST_SECTION="$sec" bash scripts/check_ci_push_reuse.sh 2>&1)"
    ctrl_rc=$?
    first_ok="$(grep -m1 '^  ok    ' <<<"$ctrl_out" || true)"
    case "$sec" in
        D) want_first='  ok    D0 ' ;;
        P) want_first='  ok    P1 ' ;;
    esac
    if [ "$ctrl_rc" -eq 0 ] && [[ "$first_ok" == "$want_first"* ]]; then
        ok "6c-$sec: check_ci_push_reuse.sh unmutated table passes with FIRST_SECTION=$sec (starts with ${want_first#  ok    })"
    else
        bad "6c-$sec: check_ci_push_reuse.sh unmutated table with FIRST_SECTION=$sec" "rc=$ctrl_rc first=[$first_ok] want=[$want_first*]"
    fi
done

# 6d: surviving mutant under rotated ordering turns --self-test RED (proves rotated self-test discriminates)
mkdir -p "$TMP/surv/scripts"
ln -s "$PWD/ci" "$TMP/surv/ci"
ln -s "$PWD/.github" "$TMP/surv/.github"
cp scripts/check_ci_push_reuse.sh scripts/ci_mg_workspace_result.sh scripts/ci_test_tier.sh scripts/ci_mg_reuse.sh "$TMP/surv/scripts/"
# Add an inert marker line whose removal does NOT break any check -> must survive and fail --self-test under rotated P-first order
printf '\n: # R-INERT\n' >> "$TMP/surv/scripts/ci_mg_reuse.sh"
surv_out="$(PUSH_REUSE_JOBS=4 bash "$TMP/surv/scripts/check_ci_push_reuse.sh" --self-test 2>&1)"
surv_rc=$?
if [ "$surv_rc" -ne 0 ] && grep -q 'SURVIVED ci_mg_reuse.sh R-INERT' <<<"$surv_out"; then
    ok "6d: check_ci_push_reuse.sh --self-test turns RED on surviving mutant under rotated order (rc=$surv_rc)"
else
    bad "6d: check_ci_push_reuse.sh --self-test rotated-order survivor" "rc=$surv_rc tail=$(tail -5 <<<"$surv_out" | tr '\n' '|')"
fi

# 6e. check_ci_push_reuse.sh bare run: a parallel section (D) that dies after its rows, before writing its
#     verdict file, MUST fail closed ("section D left no verdict") -- and that is the ONLY failure.
sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" \
    -e 's|sec_D >"\$T/s_D.out" 2>&1; echo |sec_D >"$T/s_D.out" 2>\&1; echo "partial section output before kill"; kill -9 "$BASHPID"; echo |' \
    scripts/check_ci_push_reuse.sh > "$TMP/push_reuse_seckill.sh"
if ! grep -q 'partial section output before kill' "$TMP/push_reuse_seckill.sh"; then
    bad "6e: section-kill fixture for check_ci_push_reuse.sh bare run applied" "sed did not match"
else
    psk_out="$(timeout 600 bash "$TMP/push_reuse_seckill.sh" 2>&1)"
    psk_rc=$?
    if [ "$psk_rc" -ne 0 ] && [ "$psk_rc" -ne 124 ] \
        && grep -q 'partial section output before kill' <<<"$psk_out" \
        && grep -q '^  FAIL  section D left no verdict$' <<<"$psk_out" \
        && grep -q '^check_ci_push_reuse: 1 assertion(s) FAILED$' <<<"$psk_out"; then
        ok "6e: check_ci_push_reuse.sh bare run fails closed (rc=$psk_rc) when a parallel section leaves no verdict"
    else
        bad "6e: check_ci_push_reuse.sh bare run fails closed on a section with no verdict" "rc=$psk_rc tail=$(tail -5 <<<"$psk_out" | tr '\n' '|')"
    fi
fi

# 6f. check_ci_push_reuse.sh --self-test: a base table job that dies before writing base.rc MUST refuse
#     ("base table wrote no verdict") and measure no mutant.
sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" \
    -e 's|^  ( PUSH_REUSE_IN_SELFTEST=1 timeout |  ( kill -9 "$BASHPID"; PUSH_REUSE_IN_SELFTEST=1 timeout |' \
    scripts/check_ci_push_reuse.sh > "$TMP/push_reuse_basekill.sh"
if cmp -s <(sed "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" scripts/check_ci_push_reuse.sh) "$TMP/push_reuse_basekill.sh"; then
    bad "6f: base-kill fixture for check_ci_push_reuse.sh --self-test applied" "sed did not match"
else
    pbk_out="$(timeout 900 bash "$TMP/push_reuse_basekill.sh" --self-test 2>&1)"
    pbk_rc=$?
    if [ "$pbk_rc" -ne 0 ] && [ "$pbk_rc" -ne 124 ] \
        && grep -q 'check_ci_push_reuse: base table wrote no verdict - mutants not_measured' <<<"$pbk_out" \
        && ! grep -qE '^  (killed|SURVIVED) ' <<<"$pbk_out"; then
        ok "6f: check_ci_push_reuse.sh --self-test refuses (rc=$pbk_rc) when the base table writes no verdict"
    else
        bad "6f: check_ci_push_reuse.sh --self-test refuses a base table with no verdict" "rc=$pbk_rc tail=$(tail -5 <<<"$pbk_out" | tr '\n' '|')"
    fi
fi

# 6g. check_ci_push_reuse.sh --self-test: a control job (ci_test_tier.sh, #2) that dies before writing its rc
#     MUST refuse ("control for ci_test_tier.sh wrote no verdict") and measure no mutant.
sed -e "s|^ROOT=.*|ROOT=\"$REPO_ROOT\"|" \
    -e 's|; run_as "\$subj" "\$work/ctrl\$ci_idx.sh" >|; [ "$ci_idx" != 2 ] \|\| kill -9 "$BASHPID"; run_as "$subj" "$work/ctrl$ci_idx.sh" >|' \
    scripts/check_ci_push_reuse.sh > "$TMP/push_reuse_ctrlkill.sh"
if ! grep -q '\[ "$ci_idx" != 2 \] || kill -9' "$TMP/push_reuse_ctrlkill.sh"; then
    bad "6g: control-kill fixture for check_ci_push_reuse.sh --self-test applied" "sed did not match"
else
    pck_out="$(timeout 900 bash "$TMP/push_reuse_ctrlkill.sh" --self-test 2>&1)"
    pck_rc=$?
    if [ "$pck_rc" -ne 0 ] && [ "$pck_rc" -ne 124 ] \
        && grep -q 'check_ci_push_reuse: control for ci_test_tier.sh wrote no verdict - mutants not_measured' <<<"$pck_out" \
        && ! grep -qE '^  (killed|SURVIVED) ' <<<"$pck_out"; then
        ok "6g: check_ci_push_reuse.sh --self-test refuses (rc=$pck_rc) when a control writes no verdict"
    else
        bad "6g: check_ci_push_reuse.sh --self-test refuses a control with no verdict" "rc=$pck_rc tail=$(tail -5 <<<"$pck_out" | tr '\n' '|')"
    fi
fi

# 6h. check_ci_push_reuse.sh --self-test: an all-zero PUSH_REUSE_JOBS (00) MUST be refused, never an endless slot wait.
pjz_out="$(PUSH_REUSE_JOBS=00 timeout 60 bash scripts/check_ci_push_reuse.sh --self-test 2>&1)"
pjz_rc=$?
if [ "$pjz_rc" -eq 1 ] && grep -q "PUSH_REUSE_JOBS='00' is not a positive count" <<<"$pjz_out"; then
    ok "6h: check_ci_push_reuse.sh --self-test refuses PUSH_REUSE_JOBS=00 (rc=$pjz_rc)"
else
    bad "6h: check_ci_push_reuse.sh --self-test refuses PUSH_REUSE_JOBS=00" "rc=$pjz_rc tail=$(tail -3 <<<"$pjz_out" | tr '\n' '|')"
fi

printf '%d passed, %d failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
