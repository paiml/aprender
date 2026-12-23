import ProvableContracts.Theorems.Autograd.Linear
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Negative Log-Likelihood Loss: Backward Correctness

Proves `RightBackward` for `NLLLoss` (`nn/ucbd.rs`) with `NllBackward` (`nn/loss_backward.rs`)
under `Reduction::None`, `Reduction::Sum`, and `Reduction::Mean`, and shows that omitting the
backward step (zero gradient) fails `RightBackward`. All statements are over `ℝ` (no rounding).
-/

namespace ProvableContracts.Autograd

/-- Forward pass of `NLLLoss::forward` (`nn/ucbd.rs`) with `Reduction::None`.
The row-major index `b * C + target` is `(b, target) : Fin B × Fin C`. The Rust code checks
`target < C` and panics otherwise, so we take `t : Fin B → Fin C`. -/
noncomputable def nllNone {B C : ℕ} (t : Fin B → Fin C) (y : Fin B × Fin C → ℝ) (b : Fin B) :
    ℝ := -y (b, t b)

/-- Backward pass `NllBackward::backward` (`nn/loss_backward.rs`).
With `t : Fin B → Fin C`, each row writes `-g b` once at `(b, t b)`; other entries stay `0`. -/
noncomputable def nllBwd {B C : ℕ} (t : Fin B → Fin C) (g : Fin B → ℝ) (p : Fin B × Fin C) :
    ℝ := if p.2 = t p.1 then -g p.1 else 0

/-- Forward pass of `NLLLoss::forward` (`nn/ucbd.rs`) with `Reduction::Sum` (`loss.sum()`). -/
noncomputable def nllSum {B C : ℕ} (t : Fin B → Fin C) (y : Fin B × Fin C → ℝ) : Unit → ℝ :=
  fun _ => ∑ b : Fin B, -y (b, t b)

/-- Backward pass for `Reduction::Sum`: `SumBackward::backward` (`autograd/grad_fn.rs`) composed
with `NllBackward::backward` (`nn/loss_backward.rs`). -/
noncomputable def nllSumBwd {B C : ℕ} (t : Fin B → Fin C) (g : Unit → ℝ) : Fin B × Fin C → ℝ :=
  nllBwd t (fun _ => g ())

/-- Forward pass of `NLLLoss::forward` (`nn/ucbd.rs`) with `Reduction::Mean` (`loss.mean()`).
At `B = 0`, real `x / 0 = 0` while Rust divides by `0.0`; the theorem says nothing there. -/
noncomputable def nllMean {B C : ℕ} (t : Fin B → Fin C) (y : Fin B × Fin C → ℝ) : Unit → ℝ :=
  fun _ => (∑ b : Fin B, -y (b, t b)) / (B : ℝ)

/-- Backward pass for `Reduction::Mean`: `MeanBackward::backward` (`autograd/grad_fn.rs`) with
`NllBackward::backward` (`nn/loss_backward.rs`). At `B = 0`, real `x / 0 = 0` vs Rust `/ 0.0`. -/
noncomputable def nllMeanBwd {B C : ℕ} (t : Fin B → Fin C) (g : Unit → ℝ) : Fin B × Fin C → ℝ :=
  nllBwd t (fun _ => g () / (B : ℝ))


private lemma sum_unit (f : Unit → ℝ) : ∑ u : Unit, f u = f () :=
  Finset.sum_eq_single () (fun u _ hu => by cases u; exact (hu rfl).elim)
    (fun h => (h (Finset.mem_univ ())).elim)

private lemma asMap_nllBwd {B C : ℕ} (t : Fin B → Fin C) (g : Fin B → ℝ)
    (y : Fin B × Fin C → ℝ) : asMap (nllBwd t g) y = ∑ b : Fin B, g b * (-y (b, t b)) := by
  rw [asMap_apply]
  let idx : Fin B → Fin B × Fin C := fun b => (b, t b)
  have hsub : ∑ p ∈ Finset.univ.image idx, nllBwd t g p * y p =
      ∑ p : Fin B × Fin C, nllBwd t g p * y p :=
    Finset.sum_subset (Finset.subset_univ _) fun p _ hp => by
      have hne : p.2 ≠ t p.1 := fun heq =>
        hp (Finset.mem_image.mpr ⟨p.1, Finset.mem_univ p.1, Prod.ext rfl heq.symm⟩)
      unfold nllBwd; rw [if_neg hne, zero_mul]
  have hinj : Set.InjOn idx (Finset.univ : Finset (Fin B)) := by
    intro b₁ _ b₂ _ h; exact congrArg Prod.fst h
  rw [← hsub, Finset.sum_image hinj]
  refine Finset.sum_congr rfl fun b _ => ?_
  change (if t b = t b then -g b else 0) * y (b, t b) = g b * (-y (b, t b))
  rw [if_pos (rfl : t b = t b)]; ring

/-- `NllBackward` is the right backward step for `NLLLoss` with `Reduction::None`. -/
theorem pickedNllNone_rightBackward {B C : ℕ} (t : Fin B → Fin C) (x : Fin B × Fin C → ℝ) :
    RightBackward (nllNone t) (nllBwd t) x :=
  rightBackward_of_eq fun g y => (asMap_nllBwd t g y).symm

/-- `SumBackward` then `NllBackward` is the right backward step for `Reduction::Sum`. -/
theorem pickedNllSum_rightBackward {B C : ℕ} (t : Fin B → Fin C) (x : Fin B × Fin C → ℝ) :
    RightBackward (nllSum t) (nllSumBwd t) x :=
  rightBackward_of_eq fun g y => by
    calc ∑ u : Unit, g u * nllSum t y u = g () * ∑ b : Fin B, -y (b, t b) := sum_unit _
      _ = ∑ b : Fin B, g () * (-y (b, t b)) := by rw [Finset.mul_sum]
      _ = asMap (nllSumBwd t g) y := (asMap_nllBwd t (fun _ => g ()) y).symm

/-- `MeanBackward` then `NllBackward` is the right backward step for `Reduction::Mean`.
At `B = 0`, real `x / 0 = 0` while Rust divides by `0.0`; this theorem says nothing there. -/
theorem pickedNllMean_rightBackward {B C : ℕ} (t : Fin B → Fin C) (x : Fin B × Fin C → ℝ) :
    RightBackward (nllMean t) (nllMeanBwd t) x :=
  rightBackward_of_eq fun g y => by
    calc ∑ u : Unit, g u * nllMean t y u
        = g () * ((∑ b : Fin B, -y (b, t b)) / (B : ℝ)) := sum_unit _
      _ = (∑ b : Fin B, g () * (-y (b, t b))) / (B : ℝ) := by rw [← Finset.mul_sum]; ring
      _ = ∑ b : Fin B, (g () / (B : ℝ)) * (-y (b, t b)) := by
            rw [Finset.sum_div]; exact Finset.sum_congr rfl fun b _ => by ring
      _ = asMap (nllMeanBwd t g) y := (asMap_nllBwd t (fun _ => g () / (B : ℝ)) y).symm

/-- A detached loss with no backward step (zero gradient) fails `RightBackward`. -/
theorem pickedNllNone_zero_backward_false :
    ¬ RightBackward (nllNone (fun _ : Fin 1 => (0 : Fin 2))) (fun _ _ => 0) 0 := by
  intro hzero
  let t : Fin 1 → Fin 2 := fun _ => 0
  have hval := congrArg (fun L : (Fin 1 × Fin 2 → ℝ) →L[ℝ] ℝ => L (fun _ => 1))
    ((pickedNllNone_rightBackward t 0 (fun _ => 1)).unique (hzero (fun _ => 1)))
  dsimp only at hval; rw [asMap_nllBwd, asMap_apply] at hval
  have hlhs : ∑ _ : Fin 1, (1 : ℝ) * -1 = -1 :=
    (Finset.sum_eq_single (0 : Fin 1)
      (fun b _ hb => (hb (Fin.ext (Nat.lt_one_iff.mp b.isLt))).elim)
      (fun h => (h (Finset.mem_univ 0)).elim)).trans (by ring)
  have hrhs : ∑ _ : Fin 1 × Fin 2, (0 : ℝ) * 1 = 0 := by simp
  rw [hlhs, hrhs] at hval; exact one_ne_zero (neg_eq_zero.mp hval)

example :
    let t : Fin 2 → Fin 3 := fun b => if b = 0 then 2 else 1
    let g : Fin 2 → ℝ := fun b => if b = 0 then 3 else 5
    nllBwd t g (0, 2) = -3 ∧ nllBwd t g (0, 2) ≠ 0 ∧ nllBwd t g (1, 1) = -5 ∧
    nllBwd t g (1, 1) ≠ 0 ∧ nllBwd t g (0, 0) = 0 ∧ nllBwd t g (0, 1) = 0 ∧
    nllBwd t g (1, 0) = 0 ∧ nllBwd t g (1, 2) = 0 := by
  intro t g
  have ht0 : t 0 = 2 := by dsimp only [t]; rw [if_pos (rfl : (0 : Fin 2) = 0)]
  have ht1 : t 1 = 1 := by dsimp only [t]; exact if_neg (show (1 : Fin 2) ≠ 0 by decide)
  have h02 : nllBwd t g (0, 2) = -3 := by
    unfold nllBwd; dsimp only [g]
    rw [ht0, if_pos (rfl : (2 : Fin 3) = 2), if_pos (rfl : (0 : Fin 2) = 0)]
  have h11 : nllBwd t g (1, 1) = -5 := by
    unfold nllBwd; dsimp only [g]
    rw [ht1, if_pos (rfl : (1 : Fin 3) = 1), if_neg (show (1 : Fin 2) ≠ 0 by decide)]
  have hz (p : Fin 2 × Fin 3) (h : p.2 ≠ t p.1) : nllBwd t g p = 0 := by
    unfold nllBwd; exact if_neg h
  refine ⟨h02, by rw [h02]; norm_num, h11, by rw [h11]; norm_num,
    hz _ (by dsimp only; rw [ht0]; decide), hz _ (by dsimp only; rw [ht0]; decide),
    hz _ (by dsimp only; rw [ht1]; decide), hz _ (by dsimp only; rw [ht1]; decide)⟩

end ProvableContracts.Autograd
