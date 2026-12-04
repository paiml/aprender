---
name: contracts gate regen with a PV_BIN override (PMAT-7510)
description: contracts_gate.sh has no `check` mode; regen is one step; PV_BIN skips the cargo build in pv_bin.sh; detached-worktree commits vs a branch checked out elsewhere
metadata:
  type: project
---

`scripts/contracts_gate.sh` takes step names only: `lint shapes consistency census regen readme provenance diff`. There is NO `check` mode; `contracts_gate.sh check` exits 3 ("no step"). The verify run is a bare `bash scripts/contracts_gate.sh` (all 8 steps, prints "8 of 8 step(s) RAN, N FAILED").

`regen` is one step: it runs `pv extract contracts` and rewrites `contracts/contracts.nt` and `contracts/shapes.ttl`. The `diff` step then asks git whether those files moved against HEAD.

`PV_BIN=<path>` is a bare-env escape hatch in `pv_bin_resolve` (scripts/pv_bin.sh ~L752): it returns the path before any `cargo build`, so the cargo-memcap wrapper is never reached. The pv it returns is not identity-checked, so build it first with the admitted LD1 cargo form.

**Why:** the regen was refused by the memcap wrapper because `pv_bin.sh` builds pv without `-j 8`. The PV_BIN path avoids that build entirely.

**How to apply:** build pv + pv-sat with the LD1 argv form into `/mnt/nvme-raid0/dev-target/map6b`, then `PV_BIN=.../debug/pv bash scripts/contracts_gate.sh regen`, then commit, re-run regen to confirm `git status --porcelain contracts/` is empty, then run the full gate with the same PV_BIN.

Commits made from a DETACHED worktree HEAD do not move any branch. If the target branch is checked out in another worktree, do not switch it. Report the sha and the ancestry relation to the orchestrator.
