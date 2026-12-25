#!/usr/bin/env bash
# schedule_base_selftest.sh -- #8029: the CI step "Pin the event's base commit as origin/main"
# must accept a scheduled run on main. A schedule carries no event base, and HEAD IS the
# origin/main tip there, so pinning the tip would compare HEAD with itself. The pinned base
# must be HEAD's first parent, the same rule a tag push uses (#5172). A root commit has no
# first parent and must still fail loudly.
#
#   schedule_base_selftest.sh [SECTIONS]   SECTIONS defaults to ci/sections.yml
set -euo pipefail

sections="${1:-ci/sections.yml}"
d=$(mktemp -d)
# shellcheck disable=SC2064
trap "rm -rf -- '${d:?}'" EXIT
step="$d/step.sh"

# The step's run block, de-indented (same extraction as advisory_step_selftest.sh).
awk '/^      - name: Pin the event.s base commit/ {on=1; next}
     on && /^      - name:/ {exit}
     on && /^        run: \|/ {run=1; next}
     on && run {sub(/^          /, ""); print}' "$sections" >"$step"
[ -s "$step" ] || { printf 'FAIL: no "Pin the event" run block in %s\n' "$sections"; exit 1; }

# run_step REPO -> runs the step as a scheduled run of REPO's HEAD on main; sets rc.
# fetch_p6.sh is stubbed: it only records its arguments, the commits are local.
run_step() {
    local r=$1
    mkdir -p "$r/scripts/ci"
    printf '#!/usr/bin/env bash\necho "$*" >>"$(dirname "$0")/fetch.log"\n' >"$r/scripts/ci/fetch_p6.sh"
    rc=0
    (cd "$r" && env -i PATH="$PATH" HOME="$HOME" GITHUB_EVENT_NAME="${2:-schedule}" GITHUB_REF="${3:-refs/heads/main}" \
        GITHUB_SHA="$(git rev-parse HEAD)" PR_BASE_SHA= MG_BASE_SHA= PUSH_BEFORE= \
        bash "$step") >"$r.out" 2>&1 || rc=$?
}

fails=0
note() { printf 'FAIL: %s\n' "$1"; fails=$((fails + 1)); }

# Case 1: two commits on main; the scheduled run must pin HEAD^ (the commit before the last change).
r1="$d/two"
git init -q -b main "$r1"
git -C "$r1" -c user.name=t -c user.email=t@t commit -q --allow-empty -m one
git -C "$r1" -c user.name=t -c user.email=t@t commit -q --allow-empty -m two
parent=$(git -C "$r1" rev-parse HEAD^)
run_step "$r1"
if [ "$rc" -ne 0 ]; then
    note "schedule on main exited $rc (want 0): $(tail -n 2 "$r1.out" | tr '\n' ' ')"
else
    pinned=$(git -C "$r1" rev-parse refs/remotes/origin/main 2>/dev/null || echo none)
    [ "$pinned" = "$parent" ] || note "schedule pinned origin/main=$pinned, want first parent $parent (HEAD itself is vacuous)"
fi

# A hand start on main takes the same base. origin/main is put on the tip first: the arm it must not take pins that.
git -C "$r1" update-ref refs/remotes/origin/main HEAD
run_step "$r1" workflow_dispatch
pinned=$(git -C "$r1" rev-parse refs/remotes/origin/main)
[ "$rc" -eq 0 ] && [ "$pinned" = "$parent" ] || note "hand start on main: rc=$rc, pinned $pinned, want first parent $parent"

git -C "$r1" update-ref refs/remotes/origin/main HEAD
run_step "$r1" workflow_dispatch refs/heads/release/1.0.0
pinned=$(git -C "$r1" rev-parse refs/remotes/origin/main)
[ "$rc" -eq 0 ] && [ "$pinned" = "$parent" ] || note "hand start on a release branch: rc=$rc, pinned $pinned, want first parent $parent"

# Case 2: a root commit has no first parent: the step must fail, not compare with nothing.
r2="$d/root"
git init -q -b main "$r2"
git -C "$r2" -c user.name=t -c user.email=t@t commit -q --allow-empty -m only
run_step "$r2"
[ "$rc" -ne 0 ] || note "schedule on a root commit passed; it must fail loudly"

if [ "$fails" -eq 0 ]; then
    echo "schedule_base_selftest: PASS"
else
    echo "schedule_base_selftest: $fails FAIL(s)"
    exit 1
fi
