/-!
# WASM32 Runtime Budget, WebGPU Binding Split & 80% Dequant Guard (#9848 / #9885)
Contract: `contracts/wasm-and-jetson-uma-budget-v1.yaml` (`wasm32_webgpu_runtime_budget`,
`crates/aprender-train-common/src/wasm_budget.rs` and `crates/aprender-serve/src/contract_gate.rs`).
Proves all 4 clauses of `wasm32_webgpu_runtime_budget` (4 GiB ceiling, weights+KV+reserve
budget with exact deficit, forced-WebGPU refusal, ceiling binding-split coverage),
`contract_gate::dequant_verdict` 80% (`m / 5 * 4`) fail-closed RAM guard, and
serial-vs-chunked Q4K GEMV equivalence. Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Inference.Wasm32InferenceParity
def maxWasm32LinearBytes : Nat := 4294967296
inductive BudgetVerdict where
  | ok
  | invalidLimit (limit maxB : Nat)
  | exceedsLimit (req limit deficit : Nat)
  deriving DecidableEq, Repr
/-- Exact model of `wasm_budget::validate_wasm_runtime_budget`. -/
def validateWasmRuntimeBudget (weights kv reserve limit : Nat) : BudgetVerdict :=
  if limit > maxWasm32LinearBytes then .invalidLimit limit maxWasm32LinearBytes
  else
    let total := weights + kv + reserve
    if total > limit then .exceedsLimit total limit (total - limit) else .ok
/-- Exact model of `wasm_budget::plan_webgpu_tensor_bindings`. -/
def planWebgpuBindings (tensorBytes maxBinding maxPerDispatch : Nat) : Option Nat :=
  if maxBinding == 0 || maxPerDispatch == 0 then none
  else
    let req := if tensorBytes == 0 then 1 else (tensorBytes + maxBinding - 1) / maxBinding
    if req ≤ maxPerDispatch then some req else none
inductive BackendVerdict where
  | webgpu (bindings : Nat) | simd128 | scalar | errForcedUnavailable | errForcedBinding
  deriving DecidableEq, Repr
/-- Exact model of `wasm_budget::select_wasm_backend_with_split`. -/
def selectWasmBackend (webgpuAvail simdAvail forceWebgpu : Bool)
    (tensorBytes maxBinding maxPerDispatch : Nat) : BackendVerdict :=
  if webgpuAvail then
    match planWebgpuBindings tensorBytes maxBinding maxPerDispatch with
    | some k => .webgpu k
    | none => if forceWebgpu then .errForcedBinding else if simdAvail then .simd128 else .scalar
  else if forceWebgpu then .errForcedUnavailable
  else if simdAvail then .simd128 else .scalar
/-- Exact model of `contract_gate::dequant_verdict` (80% threshold `m / 5 * 4`, fail-closed on `none`). -/
def dequantVerdict (fileSize estF32 : Nat) (memTotal : Option Nat) : Bool :=
  match memTotal with
  | none => false
  | some m => decide (fileSize + estF32 ≤ m / 5 * 4)
theorem runtime_budget_exact (w kv r lim : Nat) :
    (validateWasmRuntimeBudget w kv r lim = .ok ↔ lim ≤ maxWasm32LinearBytes ∧ w + kv + r ≤ lim) ∧
    (∀ req l defB, validateWasmRuntimeBudget w kv r lim = .exceedsLimit req l defB →
      defB > 0 ∧ req = l + defB) := by
  unfold validateWasmRuntimeBudget
  constructor
  · by_cases h1 : lim > maxWasm32LinearBytes
    · simp [h1]; omega
    · by_cases h2 : w + kv + r > lim <;> simp [h1, h2] <;> omega
  · intro req l defB h
    by_cases h1 : lim > maxWasm32LinearBytes
    · simp [h1] at h
    · by_cases h2 : w + kv + r > lim
      · simp [h1, h2] at h; rcases h with ⟨rfl, rfl, rfl⟩; omega
      · simp [h1, h2] at h
theorem webgpu_binding_split_covers (tensor maxB maxD k : Nat)
    (h : planWebgpuBindings tensor maxB maxD = some k) :
    1 ≤ k ∧ k ≤ maxD ∧ tensor ≤ k * maxB := by
  unfold planWebgpuBindings at h
  by_cases hz : maxB = 0 ∨ maxD = 0
  · rcases hz with rfl | rfl <;> simp at h
  · have hbz : maxB ≠ 0 := fun e => hz (Or.inl e); have hdz : maxD ≠ 0 := fun e => hz (Or.inr e)
    have hb : maxB > 0 := Nat.pos_of_ne_zero hbz
    have h0 : (maxB == 0 || maxD == 0) = false := by simp [hbz, hdz]
    simp only [h0, Bool.false_eq_true, ↓reduceIte] at h
    by_cases ht : tensor = 0
    · subst ht; simp at h; omega
    · have htb : (tensor == 0) = false := beq_false_of_ne ht
      simp only [htb, Bool.false_eq_true, ↓reduceIte] at h
      split at h
      · injection h with hk; subst hk
        have hpos : 1 ≤ (tensor + maxB - 1) / maxB := (Nat.le_div_iff_mul_le hb).mpr (by omega)
        have hcov : tensor ≤ ((tensor + maxB - 1) / maxB) * maxB := by
          have hmod := Nat.div_add_mod (tensor + maxB - 1) maxB
          have hlt := Nat.mod_lt (tensor + maxB - 1) hb
          have hcomm : maxB * ((tensor + maxB - 1) / maxB) = ((tensor + maxB - 1) / maxB) * maxB :=
            Nat.mul_comm _ _
          omega
        exact ⟨hpos, ‹_›, hcov⟩
      · cases h
theorem dequant_80pct_bound (fileSize estF32 m : Nat) :
    dequantVerdict fileSize estF32 none = false ∧
    (dequantVerdict fileSize estF32 (some m) = true → 5 * (fileSize + estF32) ≤ 4 * m) := by
  refine ⟨rfl, ?_⟩
  intro h; simp [dequantVerdict] at h; omega
theorem serial_vs_chunked_gemv_equiv {Row Out : Type} (evalRow : Row → Out) (chunks : List (List Row)) :
    (chunks.map (List.map evalRow)).flatten = chunks.flatten.map evalRow := by
  induction chunks with
  | nil => rfl
  | cons c cs ih => simp only [List.map_cons, List.flatten_cons, List.map_append, ih]
/-- Combined soundness property for `wasm32_webgpu_runtime_budget`, 80% dequant guard, and serial Q4K parity. -/
theorem wasm32_uma_budget_and_dequant_sound {Row Out : Type} (evalRow : Row → Out) (chunks : List (List Row))
    (w kv r lim tensor maxB maxD k fileSize estF32 m : Nat) (simdAvail : Bool) :
    ((validateWasmRuntimeBudget w kv r lim = .ok ↔ lim ≤ maxWasm32LinearBytes ∧ w + kv + r ≤ lim) ∧
     (∀ req l defB, validateWasmRuntimeBudget w kv r lim = .exceedsLimit req l defB → defB > 0 ∧ req = l + defB)) ∧
    selectWasmBackend false simdAvail true tensor maxB maxD = .errForcedUnavailable ∧
    (planWebgpuBindings tensor maxB maxD = some k → 1 ≤ k ∧ k ≤ maxD ∧ tensor ≤ k * maxB) ∧
    (dequantVerdict fileSize estF32 none = false ∧
      (dequantVerdict fileSize estF32 (some m) = true → 5 * (fileSize + estF32) ≤ 4 * m)) ∧
    (chunks.map (List.map evalRow)).flatten = chunks.flatten.map evalRow :=
  ⟨runtime_budget_exact w kv r lim, rfl,
   webgpu_binding_split_covers tensor maxB maxD k,
   dequant_80pct_bound fileSize estF32 m,
   serial_vs_chunked_gemv_equiv evalRow chunks⟩
end ProvableContracts.Theorems.Inference.Wasm32InferenceParity
