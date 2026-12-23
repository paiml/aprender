# Proposal for PP-LLAMA-001-MASTER §10, "Refusals" (not applied)

Why: the sentence "No `HW_DP4A_Q4K` re-arm (correctness default, cosine 0.9186 ...)" is out of date: #9712 made DP4A the default on discrete sm_75..sm_99 except sm_87. The line numbers cited for the flag and `detect_fused_gate_up` also moved.

Replace the first two Refusals sentences with:

**Refusals.** Since #9712 discrete DP4A GPUs (sm_75..sm_99, not sm_87) run Q4_K with `HwDp4a` by default; `MWV_Q4K=1` is the control. The default stays only with a receipt under `evidence/beat-2x/w0/d1/` showing: no position below cosine 0.95, no more top-token flips than the control on the same text, and a faster writing rate. The 2026-12-23 RTX 4090 receipt meets the first and MISSES the second (flips 5 vs 2, 5 vs 3, 6 vs 5), so the default is not cleared by this row. The old 0.9186 cosine did not reproduce on these texts. `FUSED_GATE_UP=1` is accepted only when the Q4_K variant is `HwDp4a` (`crates/aprender-serve/src/cuda/gpu_profile.rs`, `detect_fused_gate_up`), where it is already on by default.

The other refusals stay as they are.
