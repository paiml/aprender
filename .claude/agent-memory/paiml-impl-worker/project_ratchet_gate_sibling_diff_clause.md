---
name: ratchet-gate-sibling-diff-clause
description: gate_cmd "git diff <sibling> HEAD -- <files> must be empty" is unsatisfiable when a later step in the same brief changes one of those files (PMAT-7510 ci-fix m17)
metadata:
  type: project
---

PMAT-7510 ci-fix m17 + Build Book (PR #7719): the brief's gate ended with
`test -z "$(git diff 04d47e6b5 HEAD -- book/src/cli/map.md book/src/SUMMARY.md scripts/check_baseline_ratchets.sh | grep -c . | grep -v '^0$')"`
while its own step 2 cherry-picked af90f8a34 (a 6-line classify() row) into
scripts/check_baseline_ratchets.sh. So the third clause fails by construction (gate exit 1);
self-test and --classify-only both exit 0.

**Why:** the sibling commit 04d47e6b5 predates af90f8a34, so any commit that adds the m17 row
necessarily differs from it. The clause only holds if the m17 row is not in the diff.

**How to apply:** when a brief asks for "diff vs sibling is empty" AND adds a commit that
touches a file in that diff, flag it as an open question instead of treating the gate as green.
Report the exact diff hunk and the exit code; do not edit the gate or the brief's steps.
Book files (map.md, SUMMARY.md) matched the sibling byte-for-byte, so only the script hunk diverges.
