---
name: pmat-query-fresh-worktree-timeout
description: First pmat query in a fresh worktree can hit the 120 s Bash timeout (index build); verify cited lines with Read instead
metadata:
  type: project
---

`pmat query "<intent>" ...` run as the first pmat call in a fresh worktree (/mnt/nvme-raid0/tmp/wt-*) hit the 120 s
Bash timeout with exit 143 while the index built. Path checks with `test -f` in the same call were instant.

**Why:** the sibling-merged index is built lazily on first use, so the first query is slow in a new checkout.

**How to apply:** when verifying a cited code fact in a spec review, Read the cited line range directly
(cheap, exact) rather than waiting on pmat. Retry pmat query only with an explicit timeout, once the index exists.
