import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# SIMD vs Scalar Argmax Equivalence (`sampling-algorithms-v1` / `SA-EQ-005`)

Models `realizar::sampling::argmax` (`crates/aprender-serve/src/sampling.rs:36-49`) and its
4-lane strided SIMD128 implementation `argmax_f32_wasm_simd128`
(`crates/aprender-serve/src/inference/wasm_simd_bookend.rs:23-59`).

The SIMD path partitions the aligned prefix `[0, s4)` (`s4 = (n / 4) * 4`) into four strided
lanes (`r, r+4, r+8, ...` for `r ∈ {0, 1, 2, 3}`), tracks per-lane maxima with `>=` (latest
index wins within each lane), merges the four lane winners horizontally with the index-ordered
rule `v > mv || (v == mv && idx >= mi)`, and folds the scalar tail `[s4, n)`.

Because the horizontal merge `betterPair` is the maximum of the total lexicographic order
`(value, index)` on `ℝ × ℕ` (commutative, associative, idempotent), strided 4-lane reduction
followed by horizontal merge and scalar tail fold returns the exact same winning token index
as scalar last-maximum `argmaxLast`, including on ties.

## Not Proved
- IEEE-754 `f32` NaN handling (`partial_cmp` returning `None`; the Rust SIMD path detects any
  NaN lane and falls back directly to `argmax_scalar`).
- Machine-level WASM128 / AVX2 / NEON intrinsic bit-encoding (proved over exact `ℝ` lanes).
-/

namespace ProvableContracts.Theorems.Sampling.SimdArgmax

/-- Index-ordered last-maximum combiner matching `wasm_simd_bookend.rs:46`:
    `if v > mv || (v == mv && idx >= mi) then (v, idx) else (mv, mi)`.
    This is the maximum in the lexicographic total order `(value, index)` on `ℝ × ℕ`. -/
noncomputable def betterPair (a b : ℝ × ℕ) : ℝ × ℕ :=
  if b.1 > a.1 ∨ (b.1 = a.1 ∧ b.2 ≥ a.2) then b else a

/-- Lifted option monoid for `betterPair`, with `none` as identity. -/
noncomputable def mergeOpt (o1 o2 : Option (ℝ × ℕ)) : Option (ℝ × ℕ) :=
  match o1, o2 with
  | none, y => y
  | x, none => x
  | some a, some b => some (betterPair a b)

/-- Fold a list of `(value, index)` pairs under `betterPair`. -/
noncomputable def foldMax (ps : List (ℝ × ℕ)) : Option (ℝ × ℕ) :=
  ps.foldl (fun acc p => mergeOpt acc (some p)) none

/-- Scalar last-maximum argmax matching `realizar::sampling::argmax` (`Iterator::max_by`):
    returns `0` on empty input, else the largest index attaining the maximum logit. -/
noncomputable def argmaxLast (xs : List ℝ) : ℕ :=
  (foldMax xs.zipIdx).elim 0 Prod.snd

/-- Strided lane `r` (`idx % 4 == r`) of an indexed prefix. -/
def stridedLane (ps : List (ℝ × ℕ)) (r : ℕ) : List (ℝ × ℕ) :=
  ps.filter (fun p => p.2 % 4 == r)

/-- 4-lane strided SIMD argmax matching `argmax_f32_wasm_simd128` (`wasm_simd_bookend.rs:23-59`):
    splits `[0, s4)` (`s4 = (n / 4) * 4`) into 4 strided lanes, reduces each lane, merges the
    4 lane winners horizontally with `betterPair`, and folds the scalar tail `[s4, n)`. -/
noncomputable def argmaxSimd4 (xs : List ℝ) : ℕ :=
  let s4 := (xs.length / 4) * 4
  let ps := xs.zipIdx
  let body := ps.take s4
  let tail := ps.drop s4
  let l0 := foldMax (stridedLane body 0)
  let l1 := foldMax (stridedLane body 1)
  let l2 := foldMax (stridedLane body 2)
  let l3 := foldMax (stridedLane body 3)
  let simdWin := mergeOpt (mergeOpt (mergeOpt l0 l1) l2) l3
  (mergeOpt simdWin (foldMax tail)).elim 0 Prod.snd

private theorem betterPair_comm (a b : ℝ × ℕ) : betterPair a b = betterPair b a := by
  unfold betterPair
  split_ifs <;> first | rfl | exact Prod.ext (by grind) (by grind)

private theorem betterPair_assoc (a b c : ℝ × ℕ) :
    betterPair (betterPair a b) c = betterPair a (betterPair b c) := by
  unfold betterPair
  split_ifs <;> first | rfl | (exfalso; grind)

private theorem mergeOpt_comm (x y : Option (ℝ × ℕ)) : mergeOpt x y = mergeOpt y x := by
  cases x <;> cases y <;> simp [mergeOpt, betterPair_comm]

private theorem mergeOpt_assoc (x y z : Option (ℝ × ℕ)) :
    mergeOpt (mergeOpt x y) z = mergeOpt x (mergeOpt y z) := by
  cases x <;> cases y <;> cases z <;> simp [mergeOpt, betterPair_assoc]

private theorem mergeOpt_none_left (x : Option (ℝ × ℕ)) : mergeOpt none x = x := rfl

private theorem mergeOpt_none_right (x : Option (ℝ × ℕ)) : mergeOpt x none = x := by
  cases x <;> rfl

private theorem foldl_mergeOpt_shift (acc : Option (ℝ × ℕ)) (ps : List (ℝ × ℕ)) :
    ps.foldl (fun a p => mergeOpt a (some p)) acc = mergeOpt acc (foldMax ps) := by
  induction ps generalizing acc with
  | nil => simp [foldMax, mergeOpt_none_right]
  | cons p rest ih =>
    simp only [foldMax, List.foldl_cons, mergeOpt_none_left]
    rw [ih (mergeOpt acc (some p)), ih (some p), mergeOpt_assoc]

private theorem foldMax_cons (p : ℝ × ℕ) (ps : List (ℝ × ℕ)) :
    foldMax (p :: ps) = mergeOpt (some p) (foldMax ps) := by
  simp only [foldMax, List.foldl_cons, mergeOpt_none_left]
  exact foldl_mergeOpt_shift (some p) ps

private theorem foldMax_append (a b : List (ℝ × ℕ)) :
    foldMax (a ++ b) = mergeOpt (foldMax a) (foldMax b) := by
  induction a with
  | nil => simp [foldMax, mergeOpt_none_left]
  | cons p rest ih =>
    rw [List.cons_append, foldMax_cons, foldMax_cons, ih, mergeOpt_assoc]

private theorem foldMax_filter_split (ps : List (ℝ × ℕ)) (pred : ℝ × ℕ → Bool) :
    foldMax ps = mergeOpt (foldMax (ps.filter pred)) (foldMax (ps.filter (fun p => !pred p))) := by
  induction ps with
  | nil => simp [foldMax, mergeOpt]
  | cons p rest ih =>
    rw [foldMax_cons, ih]
    cases hp : pred p with
    | true =>
      simp only [List.filter_cons, hp, Bool.not_true, Bool.false_eq_true, ↓reduceIte, foldMax_cons]
      rw [mergeOpt_assoc]
    | false =>
      simp only [List.filter_cons, hp, Bool.not_false, Bool.false_eq_true, ↓reduceIte, foldMax_cons]
      rw [← mergeOpt_assoc, mergeOpt_comm (some p), mergeOpt_assoc]

private theorem betterPair_ge_left (a b : ℝ × ℕ) :
    a.1 < (betterPair a b).1 ∨ (a.1 = (betterPair a b).1 ∧ a.2 ≤ (betterPair a b).2) := by
  unfold betterPair
  split_ifs with h
  · rcases h with h | ⟨heq, hge⟩
    · exact Or.inl h
    · exact Or.inr ⟨heq.symm, hge⟩
  · exact Or.inr ⟨rfl, le_rfl⟩

private theorem betterPair_ge_right (a b : ℝ × ℕ) :
    b.1 < (betterPair a b).1 ∨ (b.1 = (betterPair a b).1 ∧ b.2 ≤ (betterPair a b).2) := by
  rw [betterPair_comm]
  exact betterPair_ge_left b a

private theorem lex_trans {a b c : ℝ × ℕ}
    (h1 : a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2))
    (h2 : b.1 < c.1 ∨ (b.1 = c.1 ∧ b.2 ≤ c.2)) :
    a.1 < c.1 ∨ (a.1 = c.1 ∧ a.2 ≤ c.2) := by
  rcases h1 with h1 | ⟨e1, l1⟩ <;> rcases h2 with h2 | ⟨e2, l2⟩
  · exact Or.inl (lt_trans h1 h2)
  · exact Or.inl (e2 ▸ h1)
  · exact Or.inl (e1 ▸ h2)
  · exact Or.inr ⟨e1.trans e2, le_trans l1 l2⟩

private theorem foldMax_spec (ps : List (ℝ × ℕ)) (h : ps ≠ []) :
    ∃ m, foldMax ps = some m ∧ m ∈ ps ∧
      ∀ p ∈ ps, p.1 < m.1 ∨ (p.1 = m.1 ∧ p.2 ≤ m.2) := by
  induction ps with
  | nil => exact absurd rfl h
  | cons a rest ih =>
    cases rest with
    | nil =>
      refine ⟨a, ?_, List.mem_cons_self .., ?_⟩
      · simp [foldMax, mergeOpt]
      · intro p hp
        simp only [List.mem_singleton] at hp
        subst hp
        exact Or.inr ⟨rfl, le_rfl⟩
    | cons b tail =>
      obtain ⟨m, hfold, hmem, hmax⟩ := ih (List.cons_ne_nil b tail)
      refine ⟨betterPair a m, ?_, ?_, ?_⟩
      · rw [foldMax_cons, hfold]; rfl
      · unfold betterPair
        split_ifs
        · exact List.mem_cons_of_mem a hmem
        · exact List.mem_cons_self ..
      · intro p hp
        rcases List.mem_cons.1 hp with rfl | hp'
        · exact betterPair_ge_left p m
        · exact lex_trans (hmax p hp') (betterPair_ge_right a m)

/-- `argmaxLast` on any non-empty list returns an in-bounds index that attains the global
    maximum and is the largest index among all tied maximizers. -/
theorem argmaxLast_is_last_max {xs : List ℝ} (hxs : xs ≠ []) :
    ∃ h : argmaxLast xs < xs.length,
      (∀ j (hj : j < xs.length), xs[j] ≤ xs[argmaxLast xs]) ∧
      (∀ j (hj : j < xs.length), xs[j] = xs[argmaxLast xs] → j ≤ argmaxLast xs) := by
  have hne : xs.zipIdx ≠ [] := by
    intro heq
    have : xs = [] := by simpa using heq
    exact hxs this
  obtain ⟨m, hfold, hmem, hmax⟩ := foldMax_spec xs.zipIdx hne
  have harg : argmaxLast xs = m.2 := by simp [argmaxLast, hfold]
  have hm_spec := List.mem_zipIdx hmem
  have hm_lt : m.2 < xs.length := by omega
  have hm_val : xs[m.2]'hm_lt = m.1 := by
    have h1 := hm_spec.2.2
    simp only [Nat.sub_zero] at h1
    exact h1.symm
  have hmem_j : ∀ j (hj : j < xs.length), (xs[j]'hj, j) ∈ xs.zipIdx := by
    intro j hj
    have hjz : j < xs.zipIdx.length := by simpa using hj
    have hget : xs.zipIdx[j]'hjz = (xs[j]'hj, j) := by
      simp [List.getElem_zipIdx]
    rw [← hget]
    exact List.getElem_mem hjz
  refine ⟨harg ▸ hm_lt, ?_, ?_⟩
  · intro j hj
    have hcmp := hmax (xs[j]'hj, j) (hmem_j j hj)
    have hval : xs[argmaxLast xs]'(harg ▸ hm_lt) = m.1 := by
      simpa [harg] using hm_val
    rw [hval]
    rcases hcmp with hlt | ⟨heq, _⟩
    · exact le_of_lt hlt
    · exact le_of_eq heq
  · intro j hj heq_val
    have hcmp := hmax (xs[j]'hj, j) (hmem_j j hj)
    have hval : xs[argmaxLast xs]'(harg ▸ hm_lt) = m.1 := by
      simpa [harg] using hm_val
    rw [hval] at heq_val
    rw [harg]
    rcases hcmp with hlt | ⟨_, hle⟩
    · linarith
    · exact hle

/-- **SA-EQ-005** (`simd_sampling_equiv`): The 4-lane strided SIMD argmax with index-ordered
    horizontal reduction and scalar tail (`argmaxSimd4`) returns the exact same winning token
    index as scalar `argmaxLast` for every logit vector `xs`, including all tie cases. -/
theorem sa_simd_scalar_argmax_equiv (xs : List ℝ) :
    argmaxSimd4 xs = argmaxLast xs := by
  unfold argmaxSimd4 argmaxLast
  dsimp only
  set s4 := (xs.length / 4) * 4
  set ps := xs.zipIdx
  set body := ps.take s4
  set tail := ps.drop s4
  have hsplit_bt : foldMax ps = mergeOpt (foldMax body) (foldMax tail) := by
    have htake : body ++ tail = ps := List.take_append_drop s4 ps
    rw [← htake, foldMax_append]
  have h0 := foldMax_filter_split body (fun p => p.2 % 4 == 0)
  have h1 := foldMax_filter_split (body.filter (fun p => !(p.2 % 4 == 0))) (fun p => p.2 % 4 == 1)
  have h2 := foldMax_filter_split
    ((body.filter (fun p => !(p.2 % 4 == 0))).filter (fun p => !(p.2 % 4 == 1)))
    (fun p => p.2 % 4 == 2)
  have hf1 : (body.filter (fun p => !(p.2 % 4 == 0))).filter (fun p => p.2 % 4 == 1) =
      stridedLane body 1 := by
    rw [stridedLane, List.filter_filter]
    congr 1; funext p
    have hlt : p.2 % 4 < 4 := Nat.mod_lt _ (by omega)
    match h : p.2 % 4, hlt with
    | 0, _ | 1, _ | 2, _ | 3, _ => rfl
    | _ + 4, hlt => omega
  have hf2 : ((body.filter (fun p => !(p.2 % 4 == 0))).filter (fun p => !(p.2 % 4 == 1))).filter
      (fun p => p.2 % 4 == 2) = stridedLane body 2 := by
    rw [stridedLane, List.filter_filter, List.filter_filter]
    congr 1; funext p
    have hlt : p.2 % 4 < 4 := Nat.mod_lt _ (by omega)
    match h : p.2 % 4, hlt with
    | 0, _ | 1, _ | 2, _ | 3, _ => rfl
    | _ + 4, hlt => omega
  have hf3 : ((body.filter (fun p => !(p.2 % 4 == 0))).filter (fun p => !(p.2 % 4 == 1))).filter
      (fun p => !(p.2 % 4 == 2)) = stridedLane body 3 := by
    rw [stridedLane, List.filter_filter, List.filter_filter]
    congr 1; funext p
    have hlt : p.2 % 4 < 4 := Nat.mod_lt _ (by omega)
    match h : p.2 % 4, hlt with
    | 0, _ | 1, _ | 2, _ | 3, _ => rfl
    | _ + 4, hlt => omega
  have hbody : foldMax body =
      mergeOpt (mergeOpt (mergeOpt (foldMax (stridedLane body 0)) (foldMax (stridedLane body 1)))
        (foldMax (stridedLane body 2))) (foldMax (stridedLane body 3)) := by
    rw [h0, h1, h2, hf1, hf2, hf3]
    simp only [stridedLane]
    rw [← mergeOpt_assoc, ← mergeOpt_assoc]
  rw [hsplit_bt, hbody]

end ProvableContracts.Theorems.Sampling.SimdArgmax
