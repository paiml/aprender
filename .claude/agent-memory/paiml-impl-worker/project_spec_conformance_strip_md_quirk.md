---
name: project_spec_conformance_strip_md_quirk
description: the spec-conformance scanner strips ALL markdown ** and * from every table cell before any regex sees it, so a regex requiring literal ** never matches; the scanner is now the Rust driver (the Python was removed PMAT-7534 slice 2d)
metadata:
  type: project
---

The §6/Appendix-C/§12 join behind `scripts/spec_conformance.sh` runs every
`|`-delimited table cell through a `strip_md` step (`**` and `*` removed, then
trimmed) before any rule reads it. This applies to §6, §12 and ledger tables.
Live implementation: a private `strip_md` in each of `crates/aprender-ci-tools/src/spec_conformance_{dag,ledger,sec6}.rs`
(the Python `scripts/lib/spec_conformance.py` this was first written in is gone). A regex written against raw markdown
(`Expires\s*\*\*(\d{4}-\d{2}-\d{2})\*\*`) never matches; write it against the
post-strip text (`Expires\s+(\d{4}-\d{2}-\d{2})`).

**Why:** PMAT-974/I-26 (S0-2, issue #2889) needed the scanner to prefer the
`Expires **YYYY-MM-DD**` marker over the first bare date in a §12 root cell.
The first attempt with `**` baked in passed a unit test on a raw string and failed
silently end-to-end, because the real path always strips markdown first.

**How to apply:** when a rule inspects §6/§12/ledger cell text, test it through
`CI_TOOLS_BIN=<built bin> bash scripts/spec_conformance.sh --selftest` against a
real fixture tree, never a bare regex against the literal markdown string. The
selftest fixtures are bash `mk_root` trees built inside `selftest()`. A new case is a
`row <name> <expected-CSV-or-CLEAN> <root>` call, or a manual `_reg` block for a
derived value.

`SPEC_CONFORMANCE_TODAY` overrides "today" for the D6 expiry andon. The Rust driver
reads it too. Set it per row with a `VAR=val row ...` prefix to exercise expiry.
