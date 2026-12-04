---
name: pv contract YAML plain-scalar colon pitfall
description: pv validate rejects a contract whose plain (unquoted) scalar contains ": " — the error names only the line; fix by rewording or quoting
metadata:
  type: project
---

`pv validate contracts/<file>.yaml` fails with `Failed to parse YAML: mapping values are not allowed in this context at line N column M` when an unquoted `description:`/`test:`/`prediction:` scalar contains the sequence `: ` (colon-space), e.g. "valid domain: for Mercator". The column points into that line.

**Why:** plain YAML scalars cannot contain `: `. Found while fixing MAP-0 review findings (PMAT-7508).

**How to apply:** when editing contract prose, use `. ` or `;` instead of `: `, or single-quote the whole value. Re-run `pv validate` on each edited file before `pv extract`, because `pv extract contracts` silently drops triples for a contract that fails to parse (the .nt diff then shows deletions for it).
