---
name: quorum-review claude lane seating
description: quorum-review.sh with agy executor silently drops a claude-sonnet lane when that id is also an --author-model; the round then fails lint (cheap_seat needs one claude-code lane)
metadata:
  type: project
---

`quorum-review.sh --executor agy` with `--lane-model claude-sonnet-5-5` plus `--author-model claude-sonnet-5-5` (and/or opus/haiku author ids) does NOT seat a Claude lane. The lane falls through to a gemini model (`excluded-self-review`), so the round has duplicate gemini ids and `partial_reasons` says resamples, not independent reviewers.

**Why:** PMAT-585 excludes every declared author id from the lane chain. Declaring three Claude author ids excludes all Claude ids, so no Claude lane can seat at all. The artifact `lint` then fails with "must carry exactly one claude-code lane on cheap_seat" (PMAT-360). `agreed` stays false even when every lane says PASS.

**How to apply:** before launching, confirm the true PR author set with the orchestrator; declare only the real author model(s). If the gate needs a non-author Opus lane, an Opus-authored PR cannot get one from this launcher. Check `docs/audits/quorum-<ticket>.json` fields `lanes[].model_source`, `partial_reasons`, `lint` after every round. `--help` is not supported by quorum-review.sh (prints "unknown argument"); grep the script header for flags.
