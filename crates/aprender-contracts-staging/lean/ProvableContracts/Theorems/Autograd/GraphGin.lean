import ProvableContracts.Theorems.Autograd.GraphNorm

/-!
# GIN Aggregation Backward Steps (`gnn/gin_conv.rs`)

Proves `RightBackward` for `gnn/gin_conv.rs` `GINConv::forward_gnn`: `(1 + eps) * x_i + ∑_j x_j`
over symmetrized edges built as `take(eps) + 1`, `gather_rows`, `*`, and `scatter_add_rows`.
Proves right steps for `x` (`eps` fixed) and for `eps` (`x` fixed, giving `∑ g * x`), and
shows recording nothing for `eps` (the old `eps : f32`) is wrong with concrete numbers.
-/

namespace ProvableContracts.Autograd

/-- `gnn/gin_conv.rs` `GINConv::forward_gnn`: picks `some ()` on self edges `Sum.inl i` and
`none` on symmetrized graph edges `Sum.inr _`. -/
def ginPicks {N E D : Type*} : (N ⊕ (E ⊕ E)) × D → Option Unit
  | (Sum.inl _, _) => some ()
  | (Sum.inr _, _) => none

/-- `gnn/gin_conv.rs` edge weights `take ginPicks eps + 1`: `1 + eps ()` on self edges,
`1` elsewhere. -/
def ginWeights {N E D : Type*} (eps : Unit → ℝ) (q : (N ⊕ (E ⊕ E)) × D) : ℝ :=
  take ginPicks eps q + 1

/-- `gnn/gin_conv.rs` aggregation: `scatter_add_rows` of `gather_rows(x) * ginWeights eps`. -/
def ginAgg {N E D : Type*} [Fintype N] [Fintype E] [DecidableEq N]
    (src tgt : E → N) (x : N × D → ℝ) (eps : Unit → ℝ) : N × D → ℝ :=
  scatterAddRows (symTgt src tgt)
    (fun q => gatherRows (symSrc src tgt) x q * ginWeights eps q)

/-- Edge coefficients of `gnn/gin_conv.rs`: `1 + eps ()` on self edges, `1` elsewhere. -/
def ginCoef {N E : Type*} (eps : Unit → ℝ) : N ⊕ (E ⊕ E) → ℝ
  | Sum.inl _ => 1 + eps ()
  | Sum.inr _ => 1

/-- `gnn/gin_conv.rs` `GINConv::forward_gnn`: `ginAgg` equals `(1 + eps ()) * x (i, d)` plus
the sum over both directions of every incident edge (`src`, `tgt`, `x`, `eps` fixed). -/
theorem ginAgg_eq {N E D : Type*} [Fintype N] [Fintype E] [DecidableEq N]
    (src tgt : E → N) (x : N × D → ℝ) (eps : Unit → ℝ) (i : N) (d : D) :
    ginAgg src tgt x eps (i, d) =
      (1 + eps ()) * x (i, d) +
        ((∑ e ∈ Finset.univ.filter (fun e => tgt e = i), x (src e, d)) +
          ∑ e ∈ Finset.univ.filter (fun e => src e = i), x (tgt e, d)) := by
  unfold ginAgg scatterAddRows
  rw [Finset.sum_filter, Finset.sum_filter, Finset.sum_filter]
  simp only [Fintype.sum_sum_type, symTgt, symSrc, gatherRows, ginWeights, take, ginPicks,
    zero_add, mul_one]
  congr 1
  rw [Finset.sum_ite_eq', if_pos (Finset.mem_univ i), mul_comm, add_comm]

/-- `gnn/gin_conv.rs` `GINConv::forward_gnn` for `x`: with `eps` fixed, `propagateBwd` with
`ginCoef eps` is the right backward step (`src`, `tgt`, `eps` fixed; no hypotheses). -/
theorem ginAgg_rightBackward_x {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src tgt : E → N) (eps : Unit → ℝ) (x : N × D → ℝ) :
    RightBackward (fun y => ginAgg src tgt y eps)
      (propagateBwd (symSrc src tgt) (symTgt src tgt) (ginCoef eps)) x := by
  have hF : (fun y : N × D → ℝ => ginAgg src tgt y eps) =
      propagate (symSrc src tgt) (symTgt src tgt) (ginCoef eps) := by
    funext y p; unfold ginAgg scatterAddRows propagate
    refine Finset.sum_congr rfl fun e _ => ?_
    cases e with
    | inl _ =>
      dsimp only [gatherRows, ginWeights, take, ginPicks, ginCoef, symSrc]
      rw [mul_comm, add_comm]
    | inr e' =>
      cases e' <;> simp only [gatherRows, ginWeights, take, ginPicks, ginCoef, symSrc,
        zero_add, mul_one, one_mul]
  rw [hF]
  exact propagate_rightBackward (symSrc src tgt) (symTgt src tgt) (ginCoef eps) x

/-- `gnn/gin_conv.rs` `GINConv::forward_gnn` for `eps`: with `x` fixed, composing
`take(eps) + 1`, `* gather_rows(x)`, and `scatter_add_rows` gives the right backward step
sending `g` to `∑ p : N × D, g p * x p` (`src`, `tgt`, `x` fixed; no hypotheses). -/
theorem ginAgg_rightBackward_eps {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src tgt : E → N) (x : N × D → ℝ) (eps : Unit → ℝ) :
    RightBackward (fun e => ginAgg src tgt x e)
      (fun g _ => ∑ p : N × D, g p * x p) eps := by
  have h1 : RightBackward (take (ginPicks (N := N) (E := E) (D := D)))
      (takeBwd ginPicks) eps := take_rightBackward ginPicks eps
  have h2 : RightBackward (fun w : (N ⊕ (E ⊕ E)) × D → ℝ => fun q => w q + 1)
      (fun g => g) (take ginPicks eps) := fun g => by
    convert (asMap g).hasFDerivAt.add_const (∑ q : (N ⊕ (E ⊕ E)) × D, g q * 1) using 1
    funext w; simp only [asMap_apply, mul_add, Finset.sum_add_distrib]
  have h3 := elemScale_rightBackward (gatherRows (symSrc src tgt) x) (ginWeights eps)
  have h4 := scatterAddRows_rightBackward (symTgt src tgt)
    (elemScale (gatherRows (symSrc src tgt) x) (ginWeights eps))
  have hcomp := rightBackward_comp (rightBackward_comp (rightBackward_comp h1 h2) h3) h4
  have hF : (fun e => scatterAddRows (symTgt src tgt)
      (elemScale (gatherRows (symSrc src tgt) x) (fun q => take ginPicks e q + 1))) =
      fun e => ginAgg src tgt x e := rfl
  have hB : (fun g : N × D → ℝ => takeBwd ginPicks
      (elemScale (gatherRows (symSrc src tgt) x) (gatherRows (symTgt src tgt) g))) =
      fun g _ => ∑ p : N × D, g p * x p := by
    funext g u; cases u; unfold takeBwd
    rw [Finset.sum_filter, Fintype.sum_prod_type, Fintype.sum_sum_type, Fintype.sum_prod_type]
    have hzero : ∑ e' : E ⊕ E, ∑ d : D,
        (if ginPicks (N := N) (Sum.inr e', d) = some () then
          elemScale (gatherRows (symSrc src tgt) x) (gatherRows (symTgt src tgt) g)
            (Sum.inr e', d) else 0) = 0 :=
      Finset.sum_eq_zero fun _ _ => Finset.sum_eq_zero fun _ _ => by simp [ginPicks]
    rw [hzero, add_zero]
    refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_
    dsimp only [ginPicks, elemScale, gatherRows, symSrc, symTgt]; rw [if_pos rfl, mul_comm]
  rwa [hF, hB] at hcomp

/-- Old `gnn/gin_conv.rs` stored `eps : f32` with no backward step. That zero step is wrong
iff `∃ p, x p ≠ 0` (when `∀ p, x p = 0`, `eps` does not affect the output and zero is right).
`src`, `tgt`, `x` are fixed; no hypotheses. -/
theorem ginAgg_eps_zero_wrong {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src tgt : E → N) (x : N × D → ℝ) (eps : Unit → ℝ) :
    ¬ RightBackward (fun e => ginAgg src tgt x e) (fun _ _ => 0) eps ↔
      ∃ p : N × D, x p ≠ 0 := by
  letI : DecidableEq D := fun a b => Classical.propDecidable (a = b)
  constructor
  · intro hne
    exact Classical.byContradiction fun hall => hne <| by
      have hx0 : ∀ p, x p = 0 := fun p => Classical.byContradiction fun h => hall ⟨p, h⟩
      have h := ginAgg_rightBackward_eps src tgt x eps
      have hB : (fun (g : N × D → ℝ) (_ : Unit) => ∑ p : N × D, g p * x p) = fun _ _ => 0 := by
        funext g _; exact Finset.sum_eq_zero fun p _ => by rw [hx0 p, mul_zero]
      rwa [hB] at h
  · rintro ⟨p, hp⟩ h0
    have heq := rightBackward_unique h0 (ginAgg_rightBackward_eps src tgt x eps)
      (fun q => if q = p then 1 else 0) ()
    dsimp only at heq
    have hsum : ∑ q : N × D, (if q = p then (1 : ℝ) else 0) * x q = x p := by
      rw [Finset.sum_eq_single p]
      · rw [if_pos rfl, one_mul]
      · intro _ _ hqp; rw [if_neg hqp, zero_mul]
      · intro h; exact absurd (Finset.mem_univ p) h
    rw [hsum] at heq; exact hp heq.symm

/-- Numeric witness for old `gnn/gin_conv.rs` (`eps : f32`): on edge `0 → 1` with `x = (3, 5)`
and `g = (2, 1)`, old backward gives `0` while right gradient for `eps` is `11`
(`src`, `tgt`, `x` fixed; no hypotheses). -/
theorem ginAgg_eps_zero_wrong_numbers :
    let src : Fin 1 → Fin 2 := fun _ => 0
    let tgt : Fin 1 → Fin 2 := fun _ => 1
    let x : Fin 2 × Fin 1 → ℝ := fun p => if p.1 = 0 then 3 else 5
    let g : Fin 2 × Fin 1 → ℝ := fun p => if p.1 = 0 then 2 else 1
    let eps : Unit → ℝ := fun _ => 3 / 10
    (0 : ℝ) ≠ (∑ p : Fin 2 × Fin 1, g p * x p) ∧
      (∑ p : Fin 2 × Fin 1, g p * x p) = 11 ∧
      ¬ RightBackward (fun e => ginAgg src tgt x e) (fun _ _ => 0) eps := by
  intro src tgt x g eps
  have h10 : (1 : Fin 2) ≠ 0 := by decide
  have h11 : ∑ p : Fin 2 × Fin 1, g p * x p = 11 := by
    rw [Fintype.sum_prod_type, Fin.sum_univ_two, Fin.sum_univ_one, Fin.sum_univ_one]
    dsimp only [g, x]; simp only [if_neg h10]; norm_num
  refine ⟨by rw [h11]; norm_num, h11,
    (ginAgg_eps_zero_wrong src tgt x eps).mpr
      ⟨(0, 0), by dsimp only [x]; rw [if_pos rfl]; norm_num⟩⟩

end ProvableContracts.Autograd
