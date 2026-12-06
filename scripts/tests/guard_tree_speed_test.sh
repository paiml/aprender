#!/usr/bin/env bash
# guard_tree_speed_test.sh -- TDD acceptance and anti-swallow proofs for the
# guard_tree speed optimizations (check_review_tier, check_ladder_cells_producer,
# falsify_promote_nightly, check_ci_push_reuse).
#
# Asserts:
#   1. check_review_tier.sh --help advertises --self-test, bare [run] runs real
#      case table + surface_gaps WITHOUT re-running the 29 planted mutants, and
#      --self-test runs all 33 checks (real table + 17 code mutants + control +
#      12 table mutants + 2 surface-scan checks).
#   2. review_tier.sh --classify - classifies a batch of paths on stdin and
#      agrees with single-path --classify.
#   3. Planted-mutant RED proof on check_review_tier.sh --self-test: a surviving
#      mutant STILL exits 1 under parallel execution (never swallowed).
#   4. Planted-mutant RED proof on check_ladder_cells_producer.sh: a surviving
#      mutant exits 1, AND a mutant whose killer hint points to a passing case
#      is STILL killed by the remaining cases.
#   5. Planted-mutant RED proof on falsify_promote_nightly.sh: a mutated
#      promote_nightly.sh (missing a CHK rule) STILL exits 1 under parallel
#      fixture groups.
#   6. Planted-mutant RED proof on check_ci_push_reuse.sh: a mutated subject
#      still turns the bare table RED, and a surviving mutant still turns
#      --self-test RED even with rotated section ordering.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 2
cd "$REPO_ROOT" || exit 2

TMP="$(mktemp -d)" || exit 2
trap 'rm -rf -- "${TMP:?}"' EXIT

pass=0
fail=0
ok()  { pass=$((pass + 1)); printf 'PASS  %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf 'FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '      | %s\n' "$2"; }

# 1. check_review_tier.sh: --help advertises --self-test, bare [run] skips mutants
help_out="$(bash scripts/check_review_tier.sh --help 2>&1)"
help_rc=$?
if [ "$help_rc" -eq 0 ] && grep -q -- '--self-test' <<<"$help_out"; then
    ok "1a: check_review_tier.sh --help exits 0 and advertises --self-test"
else
    bad "1a: check_review_tier.sh --help exits 0 and advertises --self-test" "rc=$help_rc out=$help_out"
fi

bare_out="$(timeout 30 bash scripts/check_review_tier.sh 2>&1)"
bare_rc=$?
n_bare_mut="$(grep -cE '^ok    (table )?mutant ' <<<"$bare_out" || true)"
n_bare_ok="$(grep -c '^ok    ' <<<"$bare_out" || true)"
if [ "$bare_rc" -eq 0 ] && [ "$n_bare_mut" -eq 0 ] && [ "$n_bare_ok" -eq 2 ]; then
    ok "1b: check_review_tier.sh bare [run] runs real table + surface_gaps (2 ok) without duplicating mutants"
else
    bad "1b: check_review_tier.sh bare [run] skips duplicate mutants" "rc=$bare_rc ok=$n_bare_ok mutants=$n_bare_mut"
fi

# 2. review_tier.sh --classify - batch mode matches single-path --classify
batch_in=$'scripts/guard_tree.sh\ndocs/a.md\n.github/workflows/ci.yml\ncrates/aprender-core/src/lib.rs\n'
batch_out="$(printf '%s' "$batch_in" | bash scripts/review_tier.sh --classify - 2>&1)"
batch_rc=$?
want_batch="$(printf 'sensitive\tscripts/guard_tree.sh\nother\tdocs/a.md\nsensitive\t.github/workflows/ci.yml\nother\tcrates/aprender-core/src/lib.rs')"
if [ "$batch_rc" -eq 0 ] && [ "$batch_out" = "$want_batch" ]; then
    ok "2: review_tier.sh --classify - batch mode matches single-path classification"
else
    bad "2: review_tier.sh --classify - batch mode" "rc=$batch_rc got=[$(tr '\n' '|' <<<"$batch_out")]"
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
    lh_out="$(MUTANT_JOBS=4 bash "$TMP/ladder_wronghint_1.sh" 2>&1)"
    lh_rc=$?
    if [ "$lh_rc" -eq 0 ] && grep -q 'ok    mutant needle killed by: noneedle:' <<<"$lh_out"; then
        ok "4b: check_ladder_cells_producer.sh falls through a passing hint and still kills mutant via remaining cases"
    else
        bad "4b: check_ladder_cells_producer.sh wrong-hint fallthrough" "rc=$lh_rc tail=$(tail -5 <<<"$lh_out" | tr '\n' '|')"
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
    if [ "$pn_rc" -ne 0 ] && grep -q 'BROKE' <<<"$pn_out"; then
        ok "5: falsify_promote_nightly.sh turns RED (rc=$pn_rc) on broken promote_nightly.sh under parallel groups"
    else
        bad "5: falsify_promote_nightly.sh catches broken promote_nightly.sh" "rc=$pn_rc tail=$(tail -5 <<<"$pn_out" | tr '\n' '|')"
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

# 6c: rotated-order control greenness (D-first and P-first both pass on unmutated subjects)
for sec in D P; do
    ctrl_out="$(PUSH_REUSE_FIRST_SECTION="$sec" bash scripts/check_ci_push_reuse.sh 2>&1)"
    ctrl_rc=$?
    if [ "$ctrl_rc" -eq 0 ]; then
        ok "6c-$sec: check_ci_push_reuse.sh unmutated table passes with FIRST_SECTION=$sec"
    else
        bad "6c-$sec: check_ci_push_reuse.sh unmutated table with FIRST_SECTION=$sec" "rc=$ctrl_rc tail=$(tail -5 <<<"$ctrl_out" | tr '\n' '|')"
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

printf '%d passed, %d failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
