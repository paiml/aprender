import ProvableContracts.Theorems.Autograd.GraphLayers

/-!
# The Old Defect: Recording No Backward Step on Graph Propagation

Characterizes exactly when handing on zero (`Tensor::new` with no recorded step, as in
the old `gnn/mod.rs` and `nn/gnn/mod.rs`) is wrong for `propagate`: iff some summed entry
`∑_{src e = s, tgt e = t} c e` is nonzero (with `[Nonempty D]`). Gives the nonnegative-weight
corollary, the cancelling parallel-edge counterexample, and a tiny numeric graph witness.
-/

namespace ProvableContracts.Autograd

/-- Summed adjacency entry from `s` to `t`: `∑_{src e = s ∧ tgt e = t} c e`. -/
def adjEntry {S T E : Type*} [Fintype E] [DecidableEq S] [DecidableEq T]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (s : S) (t : T) : ℝ :=
  ∑ e ∈ Finset.univ.filter (fun e => src e = s ∧ tgt e = t), c e

/-- `gnn/message.rs` `propagate` expressed by summing parallel edges into `adjEntry`
(`src`, `tgt`, `c`, `x` fixed; no hypotheses). -/
lemma propagate_eq_sum_adjEntry {S T E D : Type*}
    [Fintype S] [Fintype E] [DecidableEq S] [DecidableEq T]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (x : S × D → ℝ) (t : T) (d : D) :
    propagate src tgt c x (t, d) = ∑ s : S, adjEntry src tgt c s t * x (s, d) := by
  unfold propagate adjEntry; rw [Finset.sum_filter]
  calc ∑ e : E, (if tgt e = t then c e * x (src e, d) else 0)
      = ∑ e : E, ∑ s : S, if src e = s ∧ tgt e = t then c e * x (s, d) else 0 :=
        Finset.sum_congr rfl fun e _ => by by_cases ht : tgt e = t <;> simp [ht]
    _ = ∑ s : S, ∑ e : E, if src e = s ∧ tgt e = t then c e * x (s, d) else 0 := Finset.sum_comm
    _ = ∑ s : S, (∑ e ∈ Finset.univ.filter (fun e => src e = s ∧ tgt e = t), c e) *
          x (s, d) := by
        refine Finset.sum_congr rfl fun _ _ => ?_
        rw [Finset.sum_filter, Finset.sum_mul]
        refine Finset.sum_congr rfl fun _ _ => ?_
        split_ifs
        · rfl
        · rw [zero_mul]

/-- `gnn/message.rs` `propagateBwd` expressed by summing parallel edges into `adjEntry`
(`src`, `tgt`, `c`, `g` fixed; no hypotheses). -/
lemma propagateBwd_eq_sum_adjEntry {S T E D : Type*}
    [Fintype T] [Fintype E] [DecidableEq S] [DecidableEq T]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (g : T × D → ℝ) (s : S) (d : D) :
    propagateBwd src tgt c g (s, d) = ∑ t : T, adjEntry src tgt c s t * g (t, d) := by
  unfold propagateBwd adjEntry; rw [Finset.sum_filter]
  calc ∑ e : E, (if src e = s then c e * g (tgt e, d) else 0)
      = ∑ e : E, ∑ t : T, if src e = s ∧ tgt e = t then c e * g (t, d) else 0 :=
        Finset.sum_congr rfl fun e _ => by by_cases hs : src e = s <;> simp [hs]
    _ = ∑ t : T, ∑ e : E, if src e = s ∧ tgt e = t then c e * g (t, d) else 0 := Finset.sum_comm
    _ = ∑ t : T, (∑ e ∈ Finset.univ.filter (fun e => src e = s ∧ tgt e = t), c e) *
          g (t, d) := by
        refine Finset.sum_congr rfl fun _ _ => ?_
        rw [Finset.sum_filter, Finset.sum_mul]
        refine Finset.sum_congr rfl fun _ _ => ?_
        split_ifs
        · rfl
        · rw [zero_mul]

/-- Old defect in `gnn/mod.rs` and `nn/gnn/mod.rs` (`Tensor::new`, zero backward step):
with `[Nonempty D]`, handing on zero is wrong iff some summed entry `adjEntry src tgt c s t`
is nonzero (when all vanish, `propagate` is identically `0` and zero is right; when `[Nonempty D]`
fails, the feature domain `S × D` is empty). `src`, `tgt`, `c` are fixed. -/
theorem propagate_zero_wrong_iff {S T E D : Type*}
    [Fintype S] [Fintype T] [Fintype E] [Fintype D]
    [DecidableEq S] [DecidableEq T] [Nonempty D]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (x : S × D → ℝ) :
    ¬ RightBackward (propagate src tgt c) (fun _ _ => 0) x ↔
      ∃ s t, adjEntry src tgt c s t ≠ 0 := by
  letI : DecidableEq D := fun a b => Classical.propDecidable (a = b)
  constructor
  · intro hne
    exact Classical.byContradiction fun hall => hne <| rightBackward_of_eq fun g y => by
      have hzero : ∀ s t, adjEntry src tgt c s t = 0 := fun s t =>
        Classical.byContradiction fun h => hall ⟨s, t, h⟩
      rw [asMap_apply]
      have hlhs : ∑ p : T × D, g p * propagate src tgt c y p = 0 :=
        Finset.sum_eq_zero fun p _ => by
          rw [propagate_eq_sum_adjEntry,
            Finset.sum_eq_zero fun s _ => by rw [hzero s p.1, zero_mul], mul_zero]
      have hrhs : ∑ q : S × D, (0 : ℝ) * y q = 0 :=
        Finset.sum_eq_zero fun _ _ => zero_mul _
      rw [hlhs, hrhs]
  · rintro ⟨s, t, hst⟩ h0
    obtain ⟨d₀⟩ := ‹Nonempty D›
    have heq := rightBackward_unique h0 (propagate_rightBackward src tgt c x)
      (fun q => if q = (t, d₀) then 1 else 0) (s, d₀)
    rw [propagateBwd_eq_sum_adjEntry] at heq
    have hsum : ∑ t' : T, adjEntry src tgt c s t' *
        (if (t', d₀) = (t, d₀) then (1 : ℝ) else 0) = adjEntry src tgt c s t := by
      rw [Finset.sum_eq_single t]
      · rw [if_pos rfl, mul_one]
      · intro _ _ hne; rw [if_neg fun h => hne (congrArg Prod.fst h), mul_zero]
      · intro h; exact absurd (Finset.mem_univ t) h
    rw [hsum] at heq; exact hst heq.symm

example : ¬ RightBackward
    (propagate (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => (1 : Fin 2)) (fun _ => (2 : ℝ)))
    (fun _ _ => 0) (fun _ : Fin 2 × Fin 1 => 0) :=
  (propagate_zero_wrong_iff _ _ _ _).mpr ⟨0, 1, by
    unfold adjEntry; rw [Finset.sum_filter, Fin.sum_univ_one, if_pos ⟨rfl, rfl⟩]; norm_num⟩

/-- Nonnegative-weight corollary of `propagate_zero_wrong_iff` (GCN, mean, sum, attention):
with `[Nonempty D]`, `hnn : ∀ e, 0 ≤ c e`, and `hpos : ∃ e, 0 < c e`, the zero backward step
is wrong (`src`, `tgt`, `c` fixed; by `propagate_zero_wrong_iff`, if all `c e = 0` then zero
is right). -/
theorem propagate_zero_wrong_nonneg {S T E D : Type*}
    [Fintype S] [Fintype T] [Fintype E] [Fintype D]
    [DecidableEq S] [DecidableEq T] [Nonempty D]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (x : S × D → ℝ)
    (hnn : ∀ e, 0 ≤ c e) (hpos : ∃ e, 0 < c e) :
    ¬ RightBackward (propagate src tgt c) (fun _ _ => 0) x := by
  obtain ⟨e₀, he₀⟩ := hpos
  refine (propagate_zero_wrong_iff src tgt c x).mpr ⟨src e₀, tgt e₀, ?_⟩
  have hmem : e₀ ∈ Finset.univ.filter (fun e => src e = src e₀ ∧ tgt e = tgt e₀) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ e₀, rfl, rfl⟩
  exact ne_of_gt (lt_of_lt_of_le he₀ (Finset.single_le_sum (fun e _ => hnn e) hmem))

example : ¬ RightBackward
    (propagate (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => (1 : Fin 2)) (fun _ => (1 / 2 : ℝ)))
    (fun _ _ => 0) (fun _ : Fin 2 × Fin 1 => 3) :=
  propagate_zero_wrong_nonneg _ _ _ _ (fun _ => by norm_num) ⟨0, by norm_num⟩

/-- Why "one coefficient is nonzero" is false in general: parallel edges `0 → 1` with `c = 1`
and `c = -1` have `∀ e, c e ≠ 0`, yet cancel identically so zero backward IS right
(`src`, `tgt`, `c` fixed; no hypotheses). -/
theorem propagate_cancelling_zero_right (x : Fin 2 × Fin 1 → ℝ) :
    let src : Fin 2 → Fin 2 := fun _ => 0
    let tgt : Fin 2 → Fin 2 := fun _ => 1
    let c : Fin 2 → ℝ := fun e => if e = 0 then 1 else -1
    (∀ e, c e ≠ 0) ∧ RightBackward (propagate src tgt c) (fun _ _ => 0) x := by
  intro src tgt c
  have h10 : (1 : Fin 2) ≠ 0 := by decide
  refine ⟨fun e => ?_, Classical.byContradiction fun hne => ?_⟩
  · by_cases he : e = 0
    · dsimp only [c]; rw [if_pos he]; norm_num
    · dsimp only [c]; rw [if_neg he]; norm_num
  · obtain ⟨s, t, hst⟩ := (propagate_zero_wrong_iff src tgt c x).mp hne
    apply hst; unfold adjEntry
    rw [Finset.sum_filter, Fin.sum_univ_two]; dsimp only [src, tgt, c]
    rw [if_pos (rfl : (0 : Fin 2) = 0), if_neg h10]; split_ifs <;> norm_num

/-- Numeric witness of the old defect (`gnn/mod.rs` and `nn/gnn/mod.rs` before repair): on one
edge `0 → 1` with weight `3 / 2` and `g = (0, 4)`, old zero backward gives `0` while right
backward gives `6`, and zero is not `RightBackward` (`src`, `tgt`, `c` fixed; no hypotheses). -/
theorem propagate_tiny_defect (x : Fin 2 × Fin 1 → ℝ) :
    let src : Fin 1 → Fin 2 := fun _ => 0
    let tgt : Fin 1 → Fin 2 := fun _ => 1
    let c : Fin 1 → ℝ := fun _ => 3 / 2
    let g : Fin 2 × Fin 1 → ℝ := fun p => if p.1 = 1 then 4 else 0
    (0 : ℝ) ≠ propagateBwd src tgt c g (0, 0) ∧
      propagateBwd src tgt c g (0, 0) = 6 ∧
      ¬ RightBackward (propagate src tgt c) (fun _ _ => 0) x := by
  intro src tgt c g
  have h6 : propagateBwd src tgt c g (0, 0) = 6 := by
    unfold propagateBwd; rw [Finset.sum_filter, Fin.sum_univ_one]; dsimp only [src, tgt, c, g]
    rw [if_pos (rfl : (0 : Fin 2) = 0), if_pos (rfl : (1 : Fin 2) = 1)]; norm_num
  refine ⟨by rw [h6]; norm_num, h6,
    propagate_zero_wrong_nonneg src tgt c x
      (fun _ => by dsimp only [c]; norm_num) ⟨0, by dsimp only [c]; norm_num⟩⟩

end ProvableContracts.Autograd
