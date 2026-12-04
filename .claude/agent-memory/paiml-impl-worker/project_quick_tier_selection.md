---
name: quick-tier-selection-and-shared-target-trap
description: where the PR quick tier maps diff paths to crates, and two traps when proving a gate on a remote copy
metadata:
  type: project
---

PR/merge-group/push crate selection lives in scripts/ci_test_tier.sh `selection()` (calls gate_touched_crates.sh); docs_only() makes a docs/roadmaps|audits-only diff tier=none. Helper scripts under scripts/ci/ with `--self-test`/`--mutants` (quick_tier_targets.sh style) are the way to add a rule without touching ci/sections.yml. ci_test_tier.sh --self-test needs cargo metadata (run on the remote) and ~4 min; the remote tree copy must be a real git repo with a commit (docs_only checks `git cat-file HEAD:path`).

**Trap:** with one shared CARGO_TARGET_DIR, a second tree copy reuses the first's test binary (env!("CARGO_MANIFEST_DIR") baked in) unless its sources are touched AFTER the first build; a planted-defect run then falsely passes. Touch sources right before each run and check the log for "Compiling".
