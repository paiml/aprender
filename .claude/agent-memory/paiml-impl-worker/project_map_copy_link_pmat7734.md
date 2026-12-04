---
name: map copy_link (PMAT-7734, MAP-6)
description: copy_link in aprender-present-core map/link.rs; urlstate encode has no leading '#', decode strips an optional one; encode Err branch unreachable via public API
metadata:
  type: project
---

`map/link.rs` builds `base-before-first-#` + `#` + `urlstate::encode(state)`. `encode` returns the hash WITHOUT `#`; `decode` accepts with or without. The length bound is on the whole link (`MAX_URL_LEN`), so a long base refuses even with an empty state.

**Why:** the brief said "drop everything from the first `#`"; the base can carry an old fragment.
**How to apply:** `UrlState` lives in `map::urlstate`, not the `map` root, so `use super::{urlstate::UrlState}`. The `?` on `encode` cannot fail for a state built through `UrlState::new`/`insert_extra`/`decode`, so it has no test.
