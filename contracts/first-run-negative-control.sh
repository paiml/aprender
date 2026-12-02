#!/usr/bin/env bash
# Negative control for contracts/first-run-ux-v1.yaml (FR-NEG-002, F-FR-U00-014).
# Runs every first-run row's falsification test against apr 0.75.4. The test
# bodies are READ FROM THE CONTRACT (block scalars under `test: |-`), so the
# control and the contract cannot drift apart.
#
# Row outcomes on apr 0.75.4:
#   PASS            the row passes at baseline. Allowed ONLY if listed in
#                   BASELINE_GREEN (measured 2026-11-30); otherwise a broken harness.
#   RED             exit 1 AND the failure names a reason tag (reason=output or
#                   reason=exit). Counts as the expected red.
#   NOT RUN         exit 75, or exit 1 without a reason tag, or reason=serve-start
#                   (the row never reached HTTP, so it did not measure its route).
# Exit codes: 0 every non-baseline-green row is RED with a reason;
#             1 a non-baseline-green row PASSED (the harness is broken);
#             75 NOT RUN for at least one row, or a prerequisite is missing.

want="0.75.4"
fail=0
notrun=0
here="$(cd "$(dirname "$0")" && pwd)"
yaml="$here/first-run-ux-v1.yaml"
# Measured GREEN on apr 0.75.4 (2026-11-30). A pass here is not a harness fault.
# 010 is a repo cargo test (readme snippet compile), not an apr measurement: it is green on any apr.
BASELINE_GREEN="F-FR-U00-003 F-FR-U00-004 F-FR-U00-010"
ROWS="F-FR-U00-002 F-FR-U00-003 F-FR-U00-004 F-FR-U00-005 F-FR-U00-006 F-FR-U00-007 F-FR-U00-008 F-FR-U00-009 F-FR-U00-010 F-FR-U00-011 F-FR-U00-012 F-FR-U00-013"

for bin in apr jq curl cargo pv; do
  command -v "$bin" >/dev/null 2>&1 || { echo "NOT RUN: $bin not on PATH" >&2; exit 75; }
done
[ -f "$yaml" ] || { echo "NOT RUN: contract not found: $yaml" >&2; exit 75; }
# Every row must run from nothing (isolated HOME and XDG_CACHE_HOME); a broken body is a broken harness.
bash "$here/first-run-isolation-selftest.sh" || { echo "F-FR-U00-014: a row is not isolated; the negative control is broken" >&2; exit 1; }
apr --version 2>/dev/null | grep -q "$want" || { echo "NOT RUN: apr is not $want" >&2; exit 75; }

# Print the body of the `test: |-` block of falsification test $1.
test_body() {
  awk -v id="$1" '
    $0 == "- id: " id { f = 1; next }
    f && /^- id: /     { exit }
    f && /^  test: \|-$/ { t = 1; next }
    t && /^  [^ ]/      { exit }
    t && /^    /       { sub(/^    /, ""); print; next }
    t && /^$/           { print ""; next }
  ' "$yaml"
}

in_list() { case " $2 " in *" $1 "*) return 0 ;; esac; return 1; }

for id in $ROWS; do
  body="$(test_body "$id")"
  if [ -z "$body" ]; then
    echo "$id NOT RUN: no test body in $yaml" >&2
    notrun=1
    continue
  fi
  err="$(bash -c "$body" 2>&1 >/dev/null)"
  rc=$?
  case $rc in
    0)
      if in_list "$id" "$BASELINE_GREEN"; then
        echo "$id GREEN on $want (baseline-green, measured 2026-11-30)"
      else
        echo "$id PASS on $want: the harness does not catch this row" >&2
        fail=1
      fi
      ;;
    75)
      echo "$id NOT RUN (CANNOT MEASURE, exit 75)" >&2
      notrun=1
      ;;
    *)
      if grep -qE 'reason=(output|exit)' <<<"$err" && ! grep -q 'reason=serve-start' <<<"$err"; then
        echo "$id RED on $want (exit $rc, $(grep -oE 'reason=[a-z-]+' <<<"$err" | head -n 1)), as required"
      else
        echo "$id NOT RUN: exit $rc with no named reason, or the server never started" >&2
        notrun=1
      fi
      ;;
  esac
done

if [ "$fail" -ne 0 ]; then
  echo "F-FR-U00-014: a non-baseline-green row PASSED on apr $want; the negative control is broken" >&2
  exit 1
fi
if [ "$notrun" -ne 0 ]; then
  echo "F-FR-U00-014: NOT RUN (at least one row could not be measured as RED with a reason)" >&2
  exit 75
fi
echo "F-FR-U00-014: every non-baseline-green row RED on apr $want"
exit 0
