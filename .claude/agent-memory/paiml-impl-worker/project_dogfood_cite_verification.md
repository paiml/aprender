---
name: dogfood-cite-verification
description: scripts/check_dogfood_coverage.sh evidence_path cites (#7370) - awk -F, breaks quoted row 76; most cites drift on extended_commands.rs; self-test fixtures break under a strict name check
metadata:
  type: project
---

Patterns from the #7370 attempt (2026-11-28). Not a decision; the ticket is still open.

- `docs/audits/surface_audit.csv` has 928 rows. Existence and line range of every primary cite pass on main. Row 76 has a quoted multi-range cite (`file:955-1025,1094-1276 (...)`); Python csv reads it, but `material_cited_changes` uses `awk -F,` and splits it.
- A "cited line names the feature" check (last command word or route literal on the cited range) fails about 167 of 928 rows on main. Many are real drift: `apr devices` cites extended_commands.rs:672 while `Devices {` is at 688; `apr rerank` cites 1278, the declaration is at 1304. Others are dispatch-site cites that name the item elsewhere.
- The gate self-test (`--self-test`) builds scratch ledgers whose cites name no item, so a strict name check turns every clean fixture RED. Any cite guard needs fixture rows that name their items.
- `pmat work status PMAT-<n>` can say "Item not found" for a ticket the brief names; check it before committing.
- Scratch-root probe: extract the function with `sed -n '/^check_cites()/,/^}/p'` and run it on a root that symlinks `crates/` and carries a mutated ledger.
