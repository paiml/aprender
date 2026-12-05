#!/usr/bin/env bash
# Regression test for the "Pin the event's base commit" step in ci/sections.yml.
# Every event that reaches the workspace-test shards must resolve a refinement base:
# schedule (nightly, GH-2060) behaves like workflow_dispatch and uses the origin/main tip.
# Unknown events must still fail closed.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WF="$REPO/ci/sections.yml"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# Extract the run: block of the step (body lines are indented 10 spaces).
awk '
  index($0, "- name: Pin the event") { on = 1; next }
  on && /^      - name:/ { exit }
  on && /^        run: \|/ { inrun = 1; next }
  inrun && /^          / { sub(/^          /, ""); print; next }
  inrun && /^$/ { print ""; next }
  inrun { exit }
' "$WF" > "$work/step.sh"
[ -s "$work/step.sh" ] || { echo "FAIL: pin step not found in $WF"; exit 1; }

# Throwaway repo; the fetch stub stands in for fetch_p6.sh by pointing origin/main at HEAD.
repo="$work/repo"
mkdir -p "$repo/scripts/ci"
git -C "$repo" init -q
git -C "$repo" -c user.name=t -c user.email=t@example.invalid commit -q --allow-empty -m init
printf '#!/usr/bin/env bash\ngit update-ref refs/remotes/origin/main HEAD\n' > "$repo/scripts/ci/fetch_p6.sh"

fails=0
run_case() {
  local event="$1" want_rc="$2" want_text="$3" out rc
  set +e
  out="$(cd "$repo" && env -i PATH="$PATH" HOME="$work" GITHUB_EVENT_NAME="$event" bash "$work/step.sh" 2>&1)"
  rc=$?
  set -e
  if [ "$rc" -eq "$want_rc" ] && printf '%s' "$out" | grep -q -- "$want_text"; then
    echo "PASS: event=$event rc=$rc"
  else
    echo "FAIL: event=$event rc=$rc want rc=$want_rc text=[$want_text]"
    printf '%s\n' "$out" | tail -n 5
    fails=$((fails + 1))
  fi
}

run_case schedule 0 "origin/main tip"
run_case workflow_dispatch 0 "origin/main tip"
run_case release_unknown_event 1 "has no base rule"

if [ "$fails" -ne 0 ]; then
  echo "refinement_base_test: $fails failing case(s)"
  exit 1
fi
echo "refinement_base_test: all cases passed"
