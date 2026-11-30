#!/usr/bin/env bash
# release_prev_tag_test.sh — the nightly reconcile window picks the SAME previous tag as release.yml (aprender R2, 2026-11-28).
#
# Fixture repo: v0.1.0 and v0.2.5 on main (ancestors of the target), v0.2.9 on a side branch (NOT an ancestor), v0.3.0 on main.
#   v0.2.9 sorts above every ancestor, so a sort-only pick names it and check_reconcile.sh refuses it (rc 2). Must name v0.2.5.
#   Cases:
#     1. scripts/release/prev_final_tag.sh 0.3.0 v0.3.0 prints 0.2.5, the newest ancestor (never the higher non-ancestor 0.2.9)
#     4. release-gates-nightly.yml names its previous tag through the helper (no inline sort-only pick)
#     2. no ancestor tag below the version: exit 2, never an empty name
#     3. NEGATIVE: check_reconcile.sh v0.3.0 --prev-tag v0.2.9 (non-ancestor) refuses with exit 2 and says so;
#        the gate is not lowered: a window that is not a real range never passes
set -uo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1   # fixture commits must not run host hooks or signing

here="$(cd "$(dirname "$0")/../.." && pwd)"
helper="${here}/scripts/release/prev_final_tag.sh"
check="${here}/scripts/check_reconcile.sh"
tmp="$(mktemp -d)" || exit 2
trap 'rm -rf "${tmp:?}"' EXIT
fails=0
cases=0

pass() { cases=$((cases + 1)); }
fail() { cases=$((cases + 1)); printf 'FAIL %s\n' "$1" >&2; fails=$((fails + 1)); }

repo="${tmp}/repo"
mkdir -p "$repo" && cd "$repo" || exit 2
git init -q -b main
git config user.email "test@example.invalid"
git config user.name "release-prev-tag-test"
git commit -q --allow-empty -m "base"
git tag v0.1.0
git checkout -q -b side
git commit -q --allow-empty -m "side release line"
git tag v0.2.9
git checkout -q main
git commit -q --allow-empty -m "main work 2"
git tag v0.2.5
git commit -q --allow-empty -m "main work"
git tag v0.3.0

# 1. newest ancestor-filtered prev tag (0.1.0 is also an ancestor; 0.2.9 sorts higher but is not)
got="$(bash "$helper" 0.3.0 v0.3.0 2>/dev/null)" || got="<rc=$?>"
if [ "$got" = "0.2.5" ]; then pass; else fail "prev-tag: want 0.2.5 (newest ancestor of v0.3.0), got '${got}'"; fi

# 2. nothing below 0.1.0 is an ancestor: exit 2 with no name printed
rc=0; out="$(bash "$helper" 0.1.0 v0.1.0 2>/dev/null)" || rc=$?
if [ "$rc" -eq 2 ] && [ -z "$out" ]; then pass; else fail "no-ancestor: want exit 2 and empty output, got rc=${rc} out='${out}'"; fi

# 3. negative control: the sort-only pick (v0.2.9, not an ancestor) is refused, never reconciled
rc=0; err="$(bash "$check" v0.3.0 --prev-tag v0.2.9 2>&1 >/dev/null)" || rc=$?
if [ "$rc" -eq 2 ] && grep -q "is not an ancestor" <<<"$err"; then pass
else fail "negative: want rc 2 refusal naming the ancestor, got rc=${rc} err='${err}'"; fi

# 4. the workflow really calls the helper
if grep -qF 'prev=$(bash scripts/release/prev_final_tag.sh "$last" "v$last")' "${here}/.github/workflows/release-gates-nightly.yml"; then pass
else fail "wiring: release-gates-nightly.yml does not call prev_final_tag.sh"; fi

printf 'release_prev_tag_test: %s case(s), %s failure(s)\n' "$cases" "$fails"
[ "$fails" -eq 0 ]
