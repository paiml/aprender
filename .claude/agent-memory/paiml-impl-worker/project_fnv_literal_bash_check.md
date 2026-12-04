---
name: fnv-literal-bash-check
description: Independent FNV-1a 64 literal for map_feed column_hash via bash arithmetic (PMAT-7552); saturation trap on the offset basis
metadata:
  type: project
---

Pinning a hash literal in aprender-serve map_feed tests (PMAT-7552, M27 kill): compute it with bash
arithmetic, not with the crate. Bash `$(( ))` is signed 64-bit and wraps on multiply; `printf '%016x'`
prints the two's complement.

- The FNV offset basis 0xcbf29ce484222325 is above i64::MAX. Writing it as a hex literal in bash
  saturates instead of wrapping. Use the signed decimal -3750763034362895579.
- Check the routine first: fnv(offset, 0x61) must give af63dc4c8601ec8c (published "a" vector).
- Why: an independent implementation guards against a pin that just copies the crate's own output.
- How to apply: when a test needs a fixed hash literal, reproduce the published vector before trusting the
  number, then cite the definition in a comment next to the assertion.
