set_option autoImplicit false

/-!
# PV-WAPR-006: Zero-Allocation Steady-State Edge Budget (`WAPR-SOVEREIGN-001`)

Pure core Lean 4 proof (zero Mathlib, complete proofs) formalizing the WASM edge
steady-state budget gate:
1. `checkEdgeBudget_iff`: boolean gate agrees iff 0 post-warmup allocs, memory in budget, and TTFT ≤ 250 ms.
2. `any_alloc_rejected`: any post-warmup allocation strictly fails the gate.
-/

namespace ProvableContracts.Theorems.Whisper.ZeroAllocBudget

structure WasmDecodeStep where
  postWarmupAllocs : Nat
  linearMemKiB : Nat
  maxMemKiB : Nat
  ttftMs : Nat
  deriving DecidableEq, Repr

def EdgeBudgetOk (s : WasmDecodeStep) : Prop :=
  s.postWarmupAllocs = 0 ∧ s.linearMemKiB ≤ s.maxMemKiB ∧ s.ttftMs ≤ 250

def checkEdgeBudget (s : WasmDecodeStep) : Bool :=
  decide (s.postWarmupAllocs = 0) &&
  decide (s.linearMemKiB ≤ s.maxMemKiB) &&
  decide (s.ttftMs ≤ 250)

theorem checkEdgeBudget_iff (s : WasmDecodeStep) :
    checkEdgeBudget s = true ↔ EdgeBudgetOk s := by
  unfold checkEdgeBudget EdgeBudgetOk
  simp [Bool.and_eq_true, and_assoc]

theorem any_alloc_rejected (s : WasmDecodeStep) (h : 0 < s.postWarmupAllocs) :
    checkEdgeBudget s = false := by
  unfold checkEdgeBudget
  have hne : s.postWarmupAllocs ≠ 0 := Nat.ne_of_gt h
  simp [hne]

end ProvableContracts.Theorems.Whisper.ZeroAllocBudget
