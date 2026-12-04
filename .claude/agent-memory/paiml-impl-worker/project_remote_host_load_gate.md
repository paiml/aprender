---
name: remote-host-load-gate
description: t2fw13 can sit at load 80+ on 12 threads for hours; the brief's load/nproc >= 1.0 rule then forbids any build, so write code first and return partial
metadata:
  type: project
---

Check `cat /proc/loadavg; nproc; vmstat 1 3` on t2fw13 before any build. Seen 2026-11-12: load 12 -> 98 -> 78 over ~hours, vmstat showed 40-60 runnable and 1% idle even though `ps` showed no single heavy process (many short jobs). The brief's rule (skip when load/threads >= 1.0, tell the orchestrator) means a whole phase can end with nothing measured.

**How to apply:** write sources and the contract YAML while waiting, keep the GREEN copies in the scratchpad, leave the worktree uncommitted (no unbuilt commits), and return partial=true naming the load figures. Do not switch to another build host unless the brief names it.
- cargo test takes ONE positional filter before `--`; for several tests in a contract's `test:` field write `cargo test ... --bins -- filterA filterB` (libtest accepts many).
