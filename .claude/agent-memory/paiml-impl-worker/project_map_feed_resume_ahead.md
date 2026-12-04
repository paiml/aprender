---
name: map_feed resume: client ahead of server is a snapshot (PMAT-7552)
description: crates/aprender-serve/src/map_feed resume semantics, ring capacity 0 behaviour, mutation-check recipe for the feed module
metadata:
  type: project
---

`ColumnFeed::resume` never errors on a client ahead of the server (the `FutureSeq` variant was removed, it had no other users). It returns a `Snapshot` at the server seq. Implementation uses `col.seq.checked_sub(last_seen)` in a `let ... else`.

`ColumnFeed::new(0)` is not broken: nothing is retained, so a client at head gets an empty `Replay` and any client behind gets a `Snapshot`. No clamp is needed; `ring_capacity_zero_keeps_no_batches_so_only_a_caught_up_client_replays` pins it.

**Why:** the ticket said a server restart must re-base the client, not fail it. Capacity 0 was checked as a possible clamp-to-1 case and found correct.

**How to apply:** when changing resume, keep the ahead-client branch returning a snapshot. For mutation checks, apply one `sed -i` to `map_feed/mod.rs`, run the `map_feed` filter, then `git checkout -- <file>`. Run it detached, since each mutation recompiles the lib test binary. Keep the mutation script in the scratchpad, not the worktree.
