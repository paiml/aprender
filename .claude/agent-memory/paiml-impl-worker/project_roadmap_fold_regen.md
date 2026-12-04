---
name: roadmap.yaml regen = aprender-rollup fold, not the make target
description: docs/roadmaps/roadmap.yaml is a pure fold of roadmap-base.yaml + entries/; regen with the Rust binary; make roadmap-aggregate still shells to python3
metadata:
  type: project
---

`docs/roadmaps/roadmap.yaml` must equal `aprender-rollup fold docs/roadmaps/roadmap-base.yaml docs/roadmaps/entries`
byte for byte. The tests `aprender-rollup fold::tests::the_committed_roadmap_is_the_fold_of_its_base` and
`aprender-ci-tools --test rollup_fold fold_of_the_committed_base_...` both enforce it.

**Why:** `make roadmap-aggregate` / `roadmap-aggregate-check` still run `python3 scripts/lib/roadmap_fragments.py`,
which C301 forbids (no Python). Use the Rust binary built by `cargo test -p aprender-rollup` at
`$CARGO_TARGET_DIR/debug/aprender-rollup`.

**How to apply:** when a fragment lands out of sort order, the committed file drifts. Regen with the binary,
then run `bash scripts/check_roadmap_sorted.sh` (ascending numerals per prefix). A hand-placed entry
(e.g. PMAT-7509 above PMAT-7508) fails both the sort check and the fold tests; never hand-edit, always refold.
Related: [[project_map_url_codec_layout]] for other worktree-specific cargo traps.
