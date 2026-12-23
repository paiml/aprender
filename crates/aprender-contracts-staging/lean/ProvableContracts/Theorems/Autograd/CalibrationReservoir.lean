import Mathlib.Data.List.Basic

/-!
# Calibration Reservoir Sampling

Models `Calibrator::observe_percentile`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`) with an arbitrary index source
`r : ℕ → ℕ`. Proves deterministic invariants on seen count, reservoir length, and membership.
-/

namespace ProvableContracts.Autograd

/-- One reservoir-sampling step with capacity `m` and index source `r`. -/
def reservoirStep {α : Type*} (m : ℕ) (r : ℕ → ℕ) (st : List α × ℕ) (v : α) : List α × ℕ :=
  let seen := st.2 + 1
  if st.1.length < m then
    (st.1 ++ [v], seen)
  else if r seen % seen < m then
    (st.1.set (r seen % seen) v, seen)
  else
    (st.1, seen)

private lemma mem_set_or {α : Type*} :
    ∀ (l : List α) (i : ℕ) (v a : α), a ∈ l.set i v → a ∈ l ∨ a = v
  | [], _, _, _, h => by simp at h
  | _ :: xs, 0, v, a, h => by
      change a ∈ v :: xs at h
      rw [List.mem_cons] at h
      cases h with
      | inl h => exact Or.inr h
      | inr h => exact Or.inl (List.mem_cons.mpr (Or.inr h))
  | x :: xs, i + 1, v, a, h => by
      change a ∈ x :: xs.set i v at h
      rw [List.mem_cons] at h
      cases h with
      | inl h => exact Or.inl (List.mem_cons.mpr (Or.inl h))
      | inr h =>
          cases mem_set_or xs i v a h with
          | inl h1 => exact Or.inl (List.mem_cons.mpr (Or.inr h1))
          | inr h2 => exact Or.inr h2

private lemma reservoir_step_inv {α : Type*} (m : ℕ) (r : ℕ → ℕ) (xs : List α) (k : ℕ) (v : α)
    (hlen : xs.length = min k m) :
    (reservoirStep m r (xs, k) v).2 = k + 1 ∧
      (reservoirStep m r (xs, k) v).1.length = min (k + 1) m ∧
      ∀ a ∈ (reservoirStep m r (xs, k) v).1, a ∈ xs ∨ a = v := by
  by_cases hlt : xs.length < m
  · have hst : reservoirStep m r (xs, k) v = (xs ++ [v], k + 1) := by simp [reservoirStep, hlt]
    rw [hst]
    refine ⟨rfl, ?_, fun _ ha => ?_⟩
    · simp only [List.length_append, List.length_cons, List.length_nil, Nat.min_def] at hlen ⊢
      split at hlen <;> split <;> omega
    · simp only [List.mem_append, List.mem_singleton] at ha; exact ha
  · by_cases hmod : r (k + 1) % (k + 1) < m
    · have hst : reservoirStep m r (xs, k) v = (xs.set (r (k + 1) % (k + 1)) v, k + 1) := by
        simp [reservoirStep, hlt, hmod]
      rw [hst]
      refine ⟨rfl, ?_, fun a ha => mem_set_or xs (r (k + 1) % (k + 1)) v a ha⟩
      simp only [List.length_set, Nat.min_def] at hlen ⊢
      split at hlen <;> split <;> omega
    · have hst : reservoirStep m r (xs, k) v = (xs, k + 1) := by
        simp [reservoirStep, hlt, hmod]
      rw [hst]
      refine ⟨rfl, ?_, fun _ ha => Or.inl ha⟩
      simp only [Nat.min_def] at hlen ⊢
      split at hlen <;> split <;> omega

private lemma reservoir_foldl_inv {α : Type*} (m : ℕ) (r : ℕ → ℕ) :
    ∀ (vals xs : List α) (k : ℕ), xs.length = min k m →
      let st := vals.foldl (reservoirStep m r) (xs, k)
      st.2 = k + vals.length ∧ st.1.length = min (k + vals.length) m ∧
        ∀ a ∈ st.1, a ∈ xs ∨ a ∈ vals
  | [], xs, k, hlen => by
      simp only [List.foldl_nil, List.length_nil, Nat.add_zero]
      exact ⟨trivial, hlen, fun _ ha => Or.inl ha⟩
  | v :: vs, xs, k, hlen => by
      simp only [List.foldl_cons, List.length_cons]
      have hstep := reservoir_step_inv m r xs k v hlen
      cases hst : reservoirStep m r (xs, k) v with
      | mk xs1 k1 =>
          rw [hst] at hstep
          have hk1 : k1 = k + 1 := hstep.1
          have ih := reservoir_foldl_inv m r vs xs1 k1 (by rw [hk1]; exact hstep.2.1)
          refine ⟨?_, ?_, ?_⟩
          · have h2 := ih.1; omega
          · have hl := ih.2.1
            rw [show k1 + vs.length = k + (vs.length + 1) by omega] at hl
            exact hl
          · intro a ha
            cases ih.2.2 a ha with
            | inl h1 =>
                cases hstep.2.2 a h1 with
                | inl hxs => exact Or.inl hxs
                | inr hv => exact Or.inr (List.mem_cons.mpr (Or.inl hv))
            | inr hvs => exact Or.inr (List.mem_cons.mpr (Or.inr hvs))

/-- Reservoir sampling tracks the exact seen count, caps sample length at `min vals.length m`,
and keeps only elements from `vals`. -/
theorem reservoir_sample_length_and_mem {α : Type*} (m : ℕ) (r : ℕ → ℕ) (vals : List α) :
    let st := vals.foldl (reservoirStep m r) ([], 0)
    st.2 = vals.length ∧ st.1.length = min vals.length m ∧ ∀ a ∈ st.1, a ∈ vals := by
  have h := reservoir_foldl_inv m r vals [] 0 (by simp)
  refine ⟨?_, ?_, fun a ha => ?_⟩
  · have h1 := h.1; omega
  · have h2 := h.2.1; rw [Nat.zero_add] at h2; exact h2
  · cases h.2.2 a ha with
    | inl hnil => cases hnil
    | inr hmem => exact hmem

example :
    let st := ([10, 20, 30] : List ℕ).foldl (reservoirStep 2 (fun _ => 0)) ([], 0)
    st.2 = 3 ∧ st.1.length = min 3 2 ∧ ∀ a ∈ st.1, a ∈ ([10, 20, 30] : List ℕ) :=
  reservoir_sample_length_and_mem 2 (fun _ => 0) [10, 20, 30]

end ProvableContracts.Autograd
