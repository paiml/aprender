---
name: agent loop input record (#4600) lives in aprender-orchestrate
description: run_agent_loop, InputRecord::measure, emit_ccpa_trace and the -p envelope are all in crates/aprender-orchestrate, not aprender-core. Sliding-window truncation never cuts content, so InputNotConsumed is unreachable via run_agent_loop.
metadata:
  type: project
---

`run_agent_loop` (runtime.rs), `run_agent_turn`, `reason_step` (which calls
`InputRecord::measure` before `call_with_retry`), `emit_ccpa_trace` (agent/code.rs) and
`code_envelope::envelope` are all in `crates/aprender-orchestrate`. Briefs that say
`cargo test -p aprender-core` for these will run zero matching tests.

Test homes: `agent/input_record_tests.rs` (falsify_4600_00N, with a `CountingDriver`),
`agent/code_tests.rs` `emit_trace_tests` (ccpa record). `emit_ccpa_trace` always receives a
result, so its four input keys are never null. The `result.map(...)` null path is only in
`code_envelope.rs::envelope` (the `-p` JSON document).

**Why:** `truncate_sliding_window` keeps whole messages and refuses an oversized newest
message with `ContextOverflow` (#4599). So `input_not_consumed` (consumed < sent) can only be
reached by calling `InputRecord::measure` directly. Through `run_agent_loop` the loop-level
refusal for an oversized prompt is `context_overflow`, and the driver is not called.

**How to apply:** for a run_agent_loop-level refusal test, assert `ContextOverflow` plus a
driver call count of 0, and cite the reason. Do not assert `InputNotConsumed` there unless
the truncation code starts cutting content.
