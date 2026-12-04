---
name: d6-ledger-port-rust
description: spec_conformance_ledger.rs (PMAT-7534 L0-L3) layout, Cf table source, casefold approximation, test cross-check via the bash selftest
metadata:
  type: project
---

`crates/aprender-ci-tools/src/spec_conformance_ledger.rs` ports `check_ledger` (L0-L3) from `scripts/lib/spec_conformance.py`. Unit tests are named after the bash selftest `LEDGER_*` rows, and `scripts/spec_conformance.sh --selftest` (no args) runs those same fixtures through Python, so it is the cross-check for expectations.

**Why:** the Cf table is hand-written because the crate has no general-category dependency, and `unicode-properties` is a workspace dep that this crate does not list. Python on the CI box reports Unicode 13.0.0, so U+0890..0891 (Unicode 14) are absent. `casefold()` is approximated as lower(upper(lower(s))).

**How to apply:** when porting more of the Python, reuse the private table/markdown helpers in this file rather than re-porting them. Run the Python selftest before trusting an expected string, and check Cf table drift with `unicodedata` if Unicode changes.
