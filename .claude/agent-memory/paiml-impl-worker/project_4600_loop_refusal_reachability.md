---
name: input_not_consumed is not reachable through run_agent_loop
description: For the #4600 input record, a loop-level test cannot see consumed < sent. Oversized prompts are refused as context_overflow. Check runtime.rs and runtime_helpers.rs before writing a loop-level input_not_consumed test.
metadata:
  type: project
---

`run_agent_loop` calls `run_agent_turn` with an empty history. That pushes `Message::User(query)`
and passes the same `query` to `reason_step` as the prompt. `InputRecord::measure` therefore
always measures the prompt against the identical message, so `consumed == sent`.

`truncate_messages` (runtime_helpers.rs) never cuts message content. When the last `User`
message would be evicted it refuses with `ContextOverflow` (#4599). So at the loop level an
oversized prompt is `context_overflow`, and `input_not_consumed` is reachable only at the
`InputRecord::measure` boundary (falsify_4600_001/002).

**Why:** found 2026-11-28 while adding loop-level tests for PR #7504; the brief asked for an
`input_not_consumed` loop test, which cannot be written without a production seam.

**How to apply:** do not write a loop-level `input_not_consumed` test without a production
change, and get the design call first. Use `context_overflow` (falsify_4600_006) for loop-level
refusals. The four ccpa keys are covered by `emit_user_prompt_carries_the_four_input_keys`.
