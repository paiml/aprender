---
name: viz-geo-test-build-detached
description: cargo test -p aprender-viz --features geo --lib can exceed the 10-min Bash limit when it queues for a build slot; run it detached and wait on a log marker
metadata:
  type: project
---

`cargo test -p aprender-viz --features geo --lib -j 8` with the CARGO_TARGET_DIR=/mnt/nvme-raid0/dev-target/theme wrapper
exceeded the 10-minute foreground Bash timeout (exit 143) on a fresh merge (PMAT-7509 map1b, 2026-11-30).
The same run completed detached in one further wait (1160 tests passed).

**Why:** a shared build slot queues the compile; the foreground tool call is killed, not the cargo job's result.

**How to apply:** start the command with `( ... > LOG 2>&1; echo "EXIT=$?" >> LOG ) &` and then do one bounded
wait, `timeout 540 bash -c 'until grep -q "^EXIT=" LOG; do sleep 15; done'`. Read the `test result:` line and
the EXIT marker; do not trust a log that has no EXIT line.

Related: [[project_cargo_memcap_wrapper]] (the build wrapper rules for this host).
