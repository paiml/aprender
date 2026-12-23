import ProvableContracts.Theorems.Autograd.GraphLayers
import ProvableContracts.Theorems.Autograd.Softmax

/-!
# Graph Attention Grouped Softmax (`gnn/message.rs` `attend`)

Proves `RightBackward` for the grouped softmax of single-head attention in `gnn/message.rs`
`attend` (multi-head attention applies separate independent copies per head), reusing
`softmaxRow` and `softmaxRow_rightBackward` on each target-node fibre `{e // dst e = n}`, and
showing the code's shifted-exp formula (subtract per-node maximum taken as a constant, `exp`,
divide by gathered per-node total) equals it.
-/

namespace ProvableContracts.Autograd

private lemma sum_fibre_eq_filter {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (n : N) (f : E → ℝ) :
    ∑ e : {e : E // dst e = n}, f e.1 =
      ∑ e ∈ Finset.univ.filter (fun e => dst e = n), f e := by
  letI : DecidableEq E := fun a b => Classical.propDecidable (a = b)
  rw [Finset.sum_filter]
  have h1 : ∀ x : E, (if dst x = n then f x else 0) =
      ∑ y : {e : E // dst e = n}, if y.1 = x then f y.1 else 0 := by
    intro x
    by_cases hx : dst x = n
    · rw [if_pos hx, Finset.sum_eq_single ⟨x, hx⟩]
      · rw [if_pos rfl]
      · intro y _ hy; exact if_neg fun h => hy (Subtype.ext h)
      · intro h; exact absurd (Finset.mem_univ _) h
    · rw [if_neg hx]
      refine (Finset.sum_eq_zero fun y _ => ?_).symm
      exact if_neg fun (h : y.1 = x) => hx (h ▸ y.2)
  simp_rw [h1]; rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [Finset.sum_ite_eq, if_pos (Finset.mem_univ y.1)]

private lemma sum_fibrewise {N E : Type*} [Fintype N] [Fintype E] [DecidableEq N]
    (dst : E → N) (f : E → ℝ) :
    ∑ e : E, f e = ∑ n : N, ∑ e : {e : E // dst e = n}, f e.1 := by
  simp_rw [sum_fibre_eq_filter, Finset.sum_filter]; rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [Finset.sum_ite_eq, if_pos (Finset.mem_univ (dst e))]

/-- `gnn/message.rs` `attend` (single head; multi-head runs separate copies): softmax of edge
scores `s` grouped over the fibre `{e' // dst e' = dst e}`. -/
noncomputable def groupSoftmax {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (s : E → ℝ) (e : E) : ℝ :=
  letI : Nonempty {e' : E // dst e' = dst e} := ⟨⟨e, rfl⟩⟩
  softmaxRow (fun e' : {e' : E // dst e' = dst e} => s e'.1) ⟨e, rfl⟩

/-- Backward of grouped softmax in `gnn/message.rs` `attend` (single head): `softmaxRowBwd`
on each target-node fibre `{e' // dst e' = dst e}`. -/
noncomputable def groupSoftmaxBwd {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (y g : E → ℝ) (e : E) : ℝ :=
  softmaxRowBwd (fun e' : {e' : E // dst e' = dst e} => y e'.1)
    (fun e' : {e' : E // dst e' = dst e} => g e'.1) ⟨e, rfl⟩

/-- Per-node maximum of incoming edge scores in `gnn/message.rs` `attend` (`0` if none). -/
noncomputable def nodeMax {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (s : E → ℝ) (n : N) : ℝ :=
  if h : (Finset.univ.filter (fun e => dst e = n)).Nonempty then
    (Finset.univ.filter (fun e => dst e = n)).sup' h s
  else 0

/-- `gnn/message.rs` `attend` softmax formula with fixed per-node `shift` (single head):
`exp(s e - shift (dst e)) / total (dst e)`, where `total` comes from `scatter_add_rows`. -/
noncomputable def attendAlphaShifted {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (shift : N → ℝ) (s : E → ℝ) (e : E) : ℝ :=
  let ex := fun e' => Real.exp (s e' - shift (dst e'))
  ex e / ∑ e' ∈ Finset.univ.filter (fun e' => dst e' = dst e), ex e'

/-- `gnn/message.rs` `attend` (single head; multi-head runs separate copies): subtracting any
fixed per-node `shift` (such as `nodeMax dst s₀`), taking `exp`, and dividing by the gathered
per-node total equals `groupSoftmax dst s` (`dst`, `shift`, `s` fixed; no hypotheses). -/
theorem attendAlphaShifted_eq_groupSoftmax {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (shift : N → ℝ) (s : E → ℝ) (e : E) :
    attendAlphaShifted dst shift s e = groupSoftmax dst s e := by
  haveI : Nonempty {e' : E // dst e' = dst e} := ⟨⟨e, rfl⟩⟩
  unfold attendAlphaShifted groupSoftmax; dsimp only
  rw [softmaxRow_eq_plain, sum_fibre_eq_filter dst (dst e) (fun e' => Real.exp (s e'))]
  have hden : (∑ e' ∈ Finset.univ.filter (fun e' => dst e' = dst e),
      Real.exp (s e' - shift (dst e'))) =
      (∑ e' ∈ Finset.univ.filter (fun e' => dst e' = dst e), Real.exp (s e')) /
        Real.exp (shift (dst e)) := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun e' he' => ?_
    rw [(Finset.mem_filter.mp he').2, Real.exp_sub]
  rw [hden, Real.exp_sub, div_eq_mul_inv (_ / _), inv_div, div_mul_div_comm,
    mul_comm (Real.exp (shift (dst e))),
    mul_div_mul_right _ _ (ne_of_gt (Real.exp_pos (shift (dst e))))]

private lemma groupSoftmax_fibre_eq {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (s : E → ℝ) (n : N) [Nonempty {e : E // dst e = n}]
    (e : {e : E // dst e = n}) :
    groupSoftmax dst s e.1 = softmaxRow (fun e' : {e' : E // dst e' = n} => s e'.1) e := by
  haveI : Nonempty {e' : E // dst e' = dst e.1} := ⟨⟨e.1, rfl⟩⟩
  unfold groupSoftmax
  rw [softmaxRow_eq_plain, softmaxRow_eq_plain]; dsimp only
  rw [sum_fibre_eq_filter dst (dst e.1) (fun e' => Real.exp (s e')),
    sum_fibre_eq_filter dst n (fun e' => Real.exp (s e'))]
  simp_rw [e.2]

private lemma groupSoftmaxBwd_fibre_eq {N E : Type*} [Fintype E] [DecidableEq N]
    (dst : E → N) (s g : E → ℝ) (n : N) [Nonempty {e : E // dst e = n}]
    (e : {e : E // dst e = n}) :
    groupSoftmaxBwd dst (groupSoftmax dst s) g e.1 =
      softmaxRowBwd (softmaxRow (fun e' : {e' : E // dst e' = n} => s e'.1))
        (fun e' => g e'.1) e := by
  unfold groupSoftmaxBwd softmaxRowBwd; dsimp only
  rw [groupSoftmax_fibre_eq dst s n e]; congr 2
  have hr : ∀ e' : {e' : E // dst e' = n},
      g e'.1 * softmaxRow (fun e'' : {e'' : E // dst e'' = n} => s e''.1) e' =
        g e'.1 * groupSoftmax dst s e'.1 := fun e' =>
    congrArg (g e'.1 * ·) (groupSoftmax_fibre_eq dst s n e').symm
  simp_rw [hr]
  rw [sum_fibre_eq_filter dst (dst e.1) (fun e' => g e' * groupSoftmax dst s e'),
    sum_fibre_eq_filter dst n (fun e' => g e' * groupSoftmax dst s e')]
  simp_rw [e.2]

private lemma hasFDerivAt_restrict_comp {E κ : Type*} [Fintype E] [Fintype κ]
    (ι : κ → E) {F : (κ → ℝ) → κ → ℝ} {bwd : (κ → ℝ) → κ → ℝ} {s : E → ℝ}
    (h : RightBackward F bwd (fun k => s (ι k))) (g : E → ℝ) :
    HasFDerivAt (fun y : E → ℝ => ∑ k : κ, g (ι k) * F (fun j => y (ι j)) k)
      (∑ k : κ, bwd (fun j => g (ι j)) k •
        (ContinuousLinearMap.proj (ι k) : (E → ℝ) →L[ℝ] ℝ)) s := by
  have hrow : HasFDerivAt (fun y : E → ℝ => fun k : κ => y (ι k))
      (ContinuousLinearMap.pi fun k => ContinuousLinearMap.proj (ι k) :
        (E → ℝ) →L[ℝ] (κ → ℝ)) s :=
    hasFDerivAt_pi.mpr fun k => hasFDerivAt_apply (ι k) s
  have hcomp := (h (fun k => g (ι k))).comp s hrow
  have hD : (asMap (bwd (fun k => g (ι k)))).comp
      (ContinuousLinearMap.pi fun k => ContinuousLinearMap.proj (ι k) :
        (E → ℝ) →L[ℝ] (κ → ℝ)) =
      ∑ k : κ, bwd (fun j => g (ι j)) k •
        (ContinuousLinearMap.proj (ι k) : (E → ℝ) →L[ℝ] ℝ) := by
    apply ContinuousLinearMap.ext; intro v; simp [asMap]
  rw [hD] at hcomp; exact hcomp

/-- `gnn/message.rs` `attend` (single head; multi-head runs separate copies):
`groupSoftmaxBwd dst (groupSoftmax dst s)` is the right backward step of `groupSoftmax dst`
at every `s` (`dst` fixed; no hypotheses, handles isolated nodes). -/
theorem groupSoftmax_rightBackward {N E : Type*} [Fintype N] [Fintype E] [DecidableEq N]
    (dst : E → N) (s : E → ℝ) :
    RightBackward (groupSoftmax dst) (groupSoftmaxBwd dst (groupSoftmax dst s)) s := by
  intro g
  have hnode (n : N) :
      HasFDerivAt (fun y : E → ℝ => ∑ e : {e : E // dst e = n}, g e.1 * groupSoftmax dst y e.1)
        (∑ e : {e : E // dst e = n}, groupSoftmaxBwd dst (groupSoftmax dst s) g e.1 •
          (ContinuousLinearMap.proj e.1 : (E → ℝ) →L[ℝ] ℝ)) s := by
    by_cases hn : Nonempty {e : E // dst e = n}
    · haveI : Nonempty {e : E // dst e = n} := hn
      have hsoft := hasFDerivAt_restrict_comp (Subtype.val : {e : E // dst e = n} → E)
        (softmaxRow_rightBackward (fun e : {e : E // dst e = n} => s e.1)) g
      have hF : (fun y : E → ℝ => ∑ e : {e : E // dst e = n},
          g e.1 * softmaxRow (fun e' => y e'.1) e) =
          fun y : E → ℝ => ∑ e : {e : E // dst e = n}, g e.1 * groupSoftmax dst y e.1 :=
        funext fun y => Finset.sum_congr rfl fun e _ => by
          rw [groupSoftmax_fibre_eq dst y n e]
      have hD : (∑ e : {e : E // dst e = n},
          softmaxRowBwd (softmaxRow (fun e' : {e' : E // dst e' = n} => s e'.1))
            (fun e' => g e'.1) e • (ContinuousLinearMap.proj e.1 : (E → ℝ) →L[ℝ] ℝ)) =
          ∑ e : {e : E // dst e = n},
            groupSoftmaxBwd dst (groupSoftmax dst s) g e.1 •
              (ContinuousLinearMap.proj e.1 : (E → ℝ) →L[ℝ] ℝ) :=
        Finset.sum_congr rfl fun e _ => by rw [groupSoftmaxBwd_fibre_eq dst s g n e]
      rwa [hF, hD] at hsoft
    · have h0 : HasFDerivAt (fun _ : E → ℝ => (0 : ℝ)) (0 : (E → ℝ) →L[ℝ] ℝ) s :=
        hasFDerivAt_const (0 : ℝ) s
      have hF : (fun _ : E → ℝ => (0 : ℝ)) =
          fun y : E → ℝ => ∑ e : {e : E // dst e = n}, g e.1 * groupSoftmax dst y e.1 :=
        funext fun _ => (Finset.sum_eq_zero fun e _ => (hn ⟨e⟩).elim).symm
      have hD : (0 : (E → ℝ) →L[ℝ] ℝ) = ∑ e : {e : E // dst e = n},
          groupSoftmaxBwd dst (groupSoftmax dst s) g e.1 •
            (ContinuousLinearMap.proj e.1 : (E → ℝ) →L[ℝ] ℝ) :=
        (Finset.sum_eq_zero fun e _ => (hn ⟨e⟩).elim).symm
      rwa [hF, hD] at h0
  have hsum := HasFDerivAt.sum fun n (_ : n ∈ (Finset.univ : Finset N)) => hnode n
  convert hsum using 1
  · funext y; simp only [Finset.sum_apply]
    exact sum_fibrewise dst (fun e => g e * groupSoftmax dst y e)
  · apply ContinuousLinearMap.ext; intro v; simp [asMap]
    exact sum_fibrewise dst (fun e => groupSoftmaxBwd dst (groupSoftmax dst s) g e * v e)

end ProvableContracts.Autograd
