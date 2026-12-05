#!/usr/bin/env bash
# check_report_mode_gates_enforced_test.sh -- proves that the 3 previously report-mode
# guards fail closed (exit 1, never silent REPORT exit 0) under DEFAULT env AND refuse
# *_ENFORCE=0 ("there is no report mode", matching scripts/release/release_readiness.sh):
#   1. scripts/check_release_t1_lanes_joined.sh  (RELEASE_T1_LANES_ENFORCE)
#   2. scripts/check_release_draft_gated.sh      (RELEASE_DRAFT_GATED_ENFORCE)
#   3. scripts/check_dogfood_row_order.sh        (DOGFOOD_ROW_ORDER_ENFORCE)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 2
AUTOPILOT="$REPO_ROOT/scripts/release/autopilot.sh"
DOGFOOD="$REPO_ROOT/scripts/dogfood.sh"

TMP="$(mktemp -d)" || exit 2
trap 'rm -rf -- "${TMP:?}"' EXIT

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

assert_rc() {
    local label="$1" want_rc="$2" forbid_report="$3"
    shift 3
    local out rc=0
    out="$("$@" 2>&1)" || rc=$?
    if [ "$rc" -ne "$want_rc" ]; then
        fail_row "$label" "got rc=$rc, want rc=$want_rc; tail: $(printf '%s\n' "$out" | tail -n 3 | tr '\n' '|')"
        return
    fi
    if [ "$forbid_report" = 1 ] && printf '%s\n' "$out" | grep -qE '^REPORT:|report mode'; then
        fail_row "$label" "output still contains REPORT/report mode: $(printf '%s\n' "$out" | grep -m1 -E '^REPORT:|report mode')"
        return
    fi
    pass_row "$label (rc=$rc)"
}

# Plant failing mutants for each of the 3 targets and verify every mutant actually mutated its target.
sed '/^t1_models() {$/a\  export CARGO_TARGET_DIR="/tmp/planted-bad"' "$AUTOPILOT" > "$TMP/mut_t1.sh"
if cmp -s "$AUTOPILOT" "$TMP/mut_t1.sh"; then
    fail_row "setup: t1_models mutant applied" "sed did not modify $AUTOPILOT"
    exit 2
fi

sed '/gh release create "\$T"/s/ --draft//' "$AUTOPILOT" > "$TMP/mut_draft.sh"
if cmp -s "$AUTOPILOT" "$TMP/mut_draft.sh"; then
    fail_row "setup: create-public mutant applied" "sed did not modify $AUTOPILOT"
    exit 2
fi

sed 's/^# ── clean-room reminder/mark bashrs-late PASS "planted"\n&/' "$DOGFOOD" > "$TMP/mut_dogfood.sh"
if cmp -s "$DOGFOOD" "$TMP/mut_dogfood.sh"; then
    fail_row "setup: late-row mutant applied" "sed did not modify $DOGFOOD"
    exit 2
fi

printf 'idx\tgate\tresult\tdur_s\tclosed_at_s\n0\tfmt\tPASS\t3\t3\n1\tbashrs\tFAIL\t60\t63\n2\ttest\tPASS\t900\t963\n' \
    > "$TMP/over_budget.tsv"

# --- 1. scripts/check_release_t1_lanes_joined.sh ---
assert_rc "t1_lanes: planted mutant fails closed under default env" 1 1 \
    env -u RELEASE_T1_LANES_ENFORCE bash "$REPO_ROOT/scripts/check_release_t1_lanes_joined.sh" "$TMP/mut_t1.sh"

assert_rc "t1_lanes: planted mutant fails closed under RELEASE_T1_LANES_ENFORCE=0" 1 1 \
    env RELEASE_T1_LANES_ENFORCE=0 bash "$REPO_ROOT/scripts/check_release_t1_lanes_joined.sh" "$TMP/mut_t1.sh"

assert_rc "t1_lanes: RELEASE_T1_LANES_ENFORCE=0 is refused even on real target" 1 1 \
    env RELEASE_T1_LANES_ENFORCE=0 bash "$REPO_ROOT/scripts/check_release_t1_lanes_joined.sh" "$AUTOPILOT"

assert_rc "t1_lanes: missing target remains ENV (rc=2) under default env" 2 1 \
    env -u RELEASE_T1_LANES_ENFORCE bash "$REPO_ROOT/scripts/check_release_t1_lanes_joined.sh" "$TMP/no_such_file.sh"

# --- 2. scripts/check_release_draft_gated.sh ---
assert_rc "draft_gated: planted mutant fails closed under default env" 1 1 \
    env -u RELEASE_DRAFT_GATED_ENFORCE bash "$REPO_ROOT/scripts/check_release_draft_gated.sh" "$TMP/mut_draft.sh"

assert_rc "draft_gated: planted mutant fails closed under RELEASE_DRAFT_GATED_ENFORCE=0" 1 1 \
    env RELEASE_DRAFT_GATED_ENFORCE=0 bash "$REPO_ROOT/scripts/check_release_draft_gated.sh" "$TMP/mut_draft.sh"

assert_rc "draft_gated: RELEASE_DRAFT_GATED_ENFORCE=0 is refused even on real target" 1 1 \
    env RELEASE_DRAFT_GATED_ENFORCE=0 bash "$REPO_ROOT/scripts/check_release_draft_gated.sh" "$AUTOPILOT"

assert_rc "draft_gated: real target passes under default env (control)" 0 1 \
    env -u RELEASE_DRAFT_GATED_ENFORCE bash "$REPO_ROOT/scripts/check_release_draft_gated.sh" "$AUTOPILOT"

assert_rc "draft_gated: real target passes under RELEASE_DRAFT_GATED_ENFORCE=1 (compat)" 0 1 \
    env RELEASE_DRAFT_GATED_ENFORCE=1 bash "$REPO_ROOT/scripts/check_release_draft_gated.sh" "$AUTOPILOT"

# --- 3. scripts/check_dogfood_row_order.sh ---
assert_rc "dogfood_row_order: planted mutant fails closed under default env" 1 1 \
    env -u DOGFOOD_ROW_ORDER_ENFORCE bash "$REPO_ROOT/scripts/check_dogfood_row_order.sh" --file "$TMP/mut_dogfood.sh"

assert_rc "dogfood_row_order: planted mutant fails closed under DOGFOOD_ROW_ORDER_ENFORCE=0" 1 1 \
    env DOGFOOD_ROW_ORDER_ENFORCE=0 bash "$REPO_ROOT/scripts/check_dogfood_row_order.sh" --file "$TMP/mut_dogfood.sh"

assert_rc "dogfood_row_order: DOGFOOD_ROW_ORDER_ENFORCE=0 is refused even on real target" 1 1 \
    env DOGFOOD_ROW_ORDER_ENFORCE=0 bash "$REPO_ROOT/scripts/check_dogfood_row_order.sh" --file "$DOGFOOD"

assert_rc "dogfood_row_order: over-budget --timing fails closed under default env" 1 1 \
    env -u DOGFOOD_ROW_ORDER_ENFORCE bash "$REPO_ROOT/scripts/check_dogfood_row_order.sh" --timing "$TMP/over_budget.tsv" --cheap-budget-s 30

assert_rc "dogfood_row_order: real target passes under default env (control)" 0 1 \
    env -u DOGFOOD_ROW_ORDER_ENFORCE bash "$REPO_ROOT/scripts/check_dogfood_row_order.sh" --file "$DOGFOOD"

assert_rc "dogfood_row_order: real target passes under DOGFOOD_ROW_ORDER_ENFORCE=1 (compat)" 0 1 \
    env DOGFOOD_ROW_ORDER_ENFORCE=1 bash "$REPO_ROOT/scripts/check_dogfood_row_order.sh" --file "$DOGFOOD"

printf '%d checks, %d failed\n' "$total" "$failed"
[ "$failed" -eq 0 ]
