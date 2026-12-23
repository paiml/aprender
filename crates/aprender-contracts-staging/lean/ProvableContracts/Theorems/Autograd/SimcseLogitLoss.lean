import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# SimCSE Supervised Logit Loss

Models `SimCSE::supervised_loss` in `crates/aprender-core/src/nn/self_supervised_byol_simcse.rs`.
For one anchor, `sims` holds the positive similarity `/ T`, every hard negative of the batch
`/ T`, and every other positive of the batch `/ T` (`1 + negatives.len() + (batch - 1)` logits),
and the loss is `log (∑ a, exp (sims a)) - sims[0]`, computed with the maximum subtracted.

The Rust function returns an `f32` and has NO backward step: the gradient theorems below are
about the formula only. All statements are about real numbers; f32 rounding and that the Rust
code follows these formulas are tested, not proved.
-/

namespace ProvableContracts.Autograd

/-- Anchor loss of `SimCSE::supervised_loss`
(`crates/aprender-core/src/nn/self_supervised_byol_simcse.rs`): `log (∑ a ∈ t, exp (z a)) - z p`
for positive index `p` and logit index set `t`. -/
noncomputable def simcseLogitLoss {ι : Type*} (p : ι) (t : Finset ι) (z : ι → ℝ) : ℝ :=
  Real.log (∑ a ∈ t, Real.exp (z a)) - z p

/-- Formula-only Fréchet derivative for `SimCSE::supervised_loss`
(`crates/aprender-core/src/nn/self_supervised_byol_simcse.rs`; the Rust code returns `f32` and
has no backward step). Holds for every finite `ι`, `p`, and `z`: the derivative of
`simcseLogitLoss p univ` is `asMap (softmax z - indicator p)`. -/
theorem simcseLogitLoss_hasFDeriv {ι : Type*} [Fintype ι] [DecidableEq ι] (p : ι) (z : ι → ℝ) :
    HasFDerivAt (simcseLogitLoss p Finset.univ)
      (asMap fun a => Real.exp (z a) / (∑ b : ι, Real.exp (z b)) - if a = p then 1 else 0) z := by
  have hpos : 0 < ∑ b : ι, Real.exp (z b) :=
    Finset.sum_pos (fun b _ => Real.exp_pos (z b)) ⟨p, Finset.mem_univ p⟩
  let pr := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ)
  have hsum := HasFDerivAt.fun_sum fun (a : ι) (_ : a ∈ Finset.univ) =>
    (Real.hasDerivAt_exp (z a)).comp_hasFDerivAt z (pr a).hasFDerivAt
  have hsub := ((Real.hasDerivAt_log (ne_of_gt hpos)).comp_hasFDerivAt z hsum).sub
    (pr p).hasFDerivAt
  change HasFDerivAt (fun y => Real.log (∑ a ∈ Finset.univ, Real.exp (y a)) - y p) _ z
  convert hsub using 1; ext v
  simp only [asMap, ContinuousLinearMap.sum_apply, pr, ContinuousLinearMap.sub_apply,
    ContinuousLinearMap.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  simp_rw [sub_mul]; rw [Finset.sum_sub_distrib, Finset.mul_sum]
  have h1 : (∑ a : ι, (if a = p then (1 : ℝ) else 0) * v a) = v p := by
    have hc : ∀ a : ι, (if a = p then (1 : ℝ) else 0) * v a = if a = p then v a else 0 := by
      intro a; by_cases ha : a = p
      · rw [if_pos ha, if_pos ha, one_mul]
      · rw [if_neg ha, if_neg ha, zero_mul]
    simp_rw [hc]; rw [Finset.sum_ite_eq' Finset.univ p v, if_pos (Finset.mem_univ p)]
  rw [h1]; congr 1
  exact Finset.sum_congr rfl fun a _ => by rw [div_eq_inv_mul, mul_assoc]

/-- Formula-only zero-sum gradient for `SimCSE::supervised_loss`
(`crates/aprender-core/src/nn/self_supervised_byol_simcse.rs`; the Rust code returns `f32` and
has no backward step). Holds for all finite `ι`, `p`, `z`: `softmax z - indicator p` sums to 0. -/
theorem simcseLogitGrad_sum_zero {ι : Type*} [Fintype ι] [DecidableEq ι] (p : ι) (z : ι → ℝ) :
    ∑ a : ι, (Real.exp (z a) / (∑ b : ι, Real.exp (z b)) - if a = p then 1 else 0) = 0 := by
  have hpos : 0 < ∑ b : ι, Real.exp (z b) :=
    Finset.sum_pos (fun b _ => Real.exp_pos (z b)) ⟨p, Finset.mem_univ p⟩
  rw [Finset.sum_sub_distrib, ← Finset.sum_div, div_self (ne_of_gt hpos),
    Finset.sum_ite_eq' Finset.univ p (fun _ => (1 : ℝ)), if_pos (Finset.mem_univ p), sub_self]

/-- Models max-subtraction invariance of `SimCSE::supervised_loss`
(`crates/aprender-core/src/nn/self_supervised_byol_simcse.rs`). Hypothesis `hp`: `p ∈ t` (true in
code as `sims[0]` is pushed first); if `t = ∅`, `log 0 = 0` would not cancel `-c`. Adding `c` to
every logit leaves the loss unchanged. -/
theorem simcseLogitLoss_shift {ι : Type*} (p : ι) (t : Finset ι) (z : ι → ℝ) (c : ℝ)
    (hp : p ∈ t) : simcseLogitLoss p t (fun a => z a + c) = simcseLogitLoss p t z := by
  have hpos : 0 < ∑ a ∈ t, Real.exp (z a) :=
    Finset.sum_pos (fun a _ => Real.exp_pos (z a)) ⟨p, hp⟩
  unfold simcseLogitLoss; simp_rw [Real.exp_add]
  rw [← Finset.sum_mul, Real.log_mul (ne_of_gt hpos) (ne_of_gt (Real.exp_pos c)), Real.log_exp]
  ring
example : simcseLogitLoss (0 : Fin 2) Finset.univ (fun i => (if i = 0 then (2 : ℝ) else 1) + 3) =
    simcseLogitLoss (0 : Fin 2) Finset.univ (fun i => if i = 0 then (2 : ℝ) else 1) :=
  simcseLogitLoss_shift 0 Finset.univ (fun i => if i = 0 then (2 : ℝ) else 1) 3 (Finset.mem_univ 0)

/-- Models negative inclusion in `SimCSE::supervised_loss`
(`crates/aprender-core/src/nn/self_supervised_byol_simcse.rs`). Hypotheses: `hp` (`p ∈ t`),
`ha` (`a ∈ t`), `hne` (`a ≠ p`). If `a ∉ t`, erasing changes nothing; if `a = p` or `t = {a}`,
erasing can empty `t` where `log 0 = 0`. Dropping any negative strictly lowers the loss, so
omitting the `batch - 1` other positives changes it. -/
theorem simcseLogitLoss_drop_lt {ι : Type*} [DecidableEq ι] (p a : ι) (t : Finset ι) (z : ι → ℝ)
    (hp : p ∈ t) (ha : a ∈ t) (hne : a ≠ p) :
    simcseLogitLoss p (t.erase a) z < simcseLogitLoss p t z := by
  have hp' : p ∈ t.erase a := Finset.mem_erase.mpr ⟨hne.symm, hp⟩
  have hpos' : 0 < ∑ b ∈ t.erase a, Real.exp (z b) :=
    Finset.sum_pos (fun b _ => Real.exp_pos (z b)) ⟨p, hp'⟩
  have hlt : ∑ b ∈ t.erase a, Real.exp (z b) < ∑ b ∈ t, Real.exp (z b) := by
    linarith [Finset.add_sum_erase t (fun b => Real.exp (z b)) ha, Real.exp_pos (z a)]
  unfold simcseLogitLoss
  exact sub_lt_sub_right (Real.log_lt_log hpos' hlt) (z p)
example : simcseLogitLoss (0 : Fin 2) (Finset.univ.erase 1) (fun i => if i = 0 then 2 else 1) <
    simcseLogitLoss (0 : Fin 2) Finset.univ (fun i => if i = 0 then 2 else 1) :=
  simcseLogitLoss_drop_lt (0 : Fin 2) 1 Finset.univ (fun i => if i = 0 then 2 else 1)
    (Finset.mem_univ 0) (Finset.mem_univ 1) (by decide)

end ProvableContracts.Autograd
