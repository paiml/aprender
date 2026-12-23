import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Add

/-!
# Gradient Reversal Layer (Adversarial Domain Adaptation)

Models `reverse_gradients` and `GradReversalBackward` in
`crates/aprender-core/src/transfer/mod.rs`.

The forward map copies its input unchanged (the identity), while the backward rule scales every
arriving gradient entry by `-s` (for scale `s`). This backward map is a deliberate adversarial
**choice of the code**, not the mathematical derivative of the forward identity map (whose true
backward map is the identity, coinciding with `-s` only at `s = -1`). The old code passed the
discriminator gradient to the encoder unchanged (`h` instead of `h * (-s)`).
-/

namespace ProvableContracts.Autograd

/-- Forward pass of gradient reversal: copies the input vector `x` unchanged.
The paired backward rule `gradReversalBwd` is a chosen adversarial sign-flip and scaling, not the
derivative of this identity map. -/
def gradReversalForward {ι : Type*} (x : ι → ℝ) : ι → ℝ := x

/-- Chosen backward rule of gradient reversal with scale `s`: multiplies every coordinate of the
arriving gradient `g` by `-s`. This is a design choice of the adversarial layer (Ganin & Lempitsky)
to push the encoder against the discriminator, not the derivative of `gradReversalForward`. -/
def gradReversalBwd {ι : Type*} (s : ℝ) (g : ι → ℝ) : ι → ℝ := fun i => g i * (-s)

private lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ i, g i * v i := by
  simp [asMap]

private lemma asMap_smul {ι : Type*} [Fintype ι] (c : ℝ) (g : ι → ℝ) :
    asMap (c • g) = c • asMap g := by
  ext v
  rw [asMap_apply, ContinuousLinearMap.smul_apply, smul_eq_mul, asMap_apply, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Pi.smul_apply, smul_eq_mul, mul_assoc]

/-- Placing gradient reversal with scale `s` before `F` leaves the forward map unchanged, scales
every backward vector `bwd g` by `-s`, and makes `gradReversalBwd s (bwd g)` the Fréchet derivative
of `y ↦ -s * ∑ i, g i * F (gradReversalForward y) i` at `x`.

- `hF`: `bwd` is the true backward map (`RightBackward`) of `F` at `x`.
- `s`: chosen reversal scale; multiplying arriving gradients by `-s` is a choice of the code rather
  than a derivative of `gradReversalForward`. -/
theorem gradReversal_then_operation {ι κ : Type*} [Fintype ι] [Fintype κ]
    (F : (ι → ℝ) → κ → ℝ) (bwd : (κ → ℝ) → ι → ℝ) (x : ι → ℝ)
    (hF : RightBackward F bwd x) (s : ℝ) :
    (fun y => F (gradReversalForward y)) = F
      ∧ (∀ g, gradReversalBwd s (bwd g) = (-s) • bwd g)
      ∧ (∀ g, HasFDerivAt
          (fun y => -s * ∑ i, g i * F (gradReversalForward y) i)
          (asMap (gradReversalBwd s (bwd g))) x) := by
  refine ⟨rfl, ?_, ?_⟩
  · intro g
    exact funext fun i => by rw [gradReversalBwd, Pi.smul_apply, smul_eq_mul, mul_comm]
  · intro g
    have h1 : gradReversalBwd s (bwd g) = (-s) • bwd g :=
      funext fun i => by rw [gradReversalBwd, Pi.smul_apply, smul_eq_mul, mul_comm]
    have hfun : (-s • fun y => ∑ i, g i * F y i) =
        (fun y => -s * ∑ i, g i * F (gradReversalForward y) i) :=
      funext fun _ => by rw [Pi.smul_apply, smul_eq_mul]; rfl
    rw [h1, asMap_smul, ← hfun]
    exact (hF g).const_smul (-s)

/-- For any nonempty index type `ι`, any scale `s ≠ -1`, and any input `x`, `gradReversalBwd s` is
NOT the true backward derivative (`RightBackward`) of the forward identity `gradReversalForward`.
This confirms that multiplying the arriving gradient by `-s` is a chosen adversarial rule rather
than the derivative of the forward copy.

- `[Nonempty ι]`: the tensor has at least one coordinate.
- `hs`: `s ≠ -1`, so `-s ≠ 1` and the backward scaling differs from the derivative `1` of the
  identity. -/
theorem gradReversal_not_rightBackward_identity {ι : Type*} [Fintype ι] [Nonempty ι]
    {s : ℝ} (hs : s ≠ -1) (x : ι → ℝ) :
    ¬ RightBackward gradReversalForward (gradReversalBwd s) x := by
  intro hRB
  let ones : ι → ℝ := fun _ => 1
  have hid : HasFDerivAt (fun y => ∑ i, ones i * gradReversalForward y i) (asMap ones) x := by
    have hfun : (fun y => ∑ i, ones i * gradReversalForward y i) = (asMap ones : (ι → ℝ) → ℝ) :=
      funext fun y => (asMap_apply ones y).symm
    rw [hfun]
    exact (asMap ones).hasFDerivAt
  have heq : asMap (gradReversalBwd s ones) = asMap ones := (hRB ones).unique hid
  have heval := congrArg (fun L => L ones) heq
  simp only [asMap_apply, gradReversalBwd, ones, one_mul, mul_one,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at heval
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hmul : (Fintype.card ι : ℝ) * -s = (Fintype.card ι : ℝ) * 1 := by
    rw [mul_one]
    exact heval
  have hneg : -s = 1 := mul_left_cancel₀ hcard hmul
  exact hs (by rw [← neg_neg s, hneg])

/-- For any scale `s ≠ -1` and any nonzero arriving gradient `h`, the reversed gradient
`gradReversalBwd s h` strictly differs from the unreversed gradient `h` that the old code passed
unchanged from the discriminator to the encoder. Scaling by `-s` is a chosen adversarial rule, not
a derivative of the forward copy.

- `hs`: `s ≠ -1`, so the chosen factor `-s` is not `1`.
- `hh`: `h ≠ 0`, i.e., the discriminator provides a nonzero gradient signal. -/
theorem gradReversal_ne_unreversed {ι : Type*} {s : ℝ} (hs : s ≠ -1)
    (h : ι → ℝ) (hh : h ≠ 0) :
    gradReversalBwd s h ≠ h := by
  intro heq
  apply hh
  funext i
  have hi : h i * -s = h i := congrFun heq i
  have hmul : h i * (-s - 1) = 0 := by rw [mul_sub, mul_one, hi, sub_self]
  rcases mul_eq_zero.mp hmul with h0 | hs0
  · exact h0
  · exfalso
    have hneg : -s = 1 := sub_eq_zero.mp hs0
    exact hs (by rw [← neg_neg s, hneg])

example :
    let F : (Fin 2 → ℝ) → Fin 2 → ℝ := fun y i => 2 * y i
    let bwd : (Fin 2 → ℝ) → Fin 2 → ℝ := fun g i => 2 * g i
    let x : Fin 2 → ℝ := fun i => if i = 0 then 1 else 2
    let h : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0
    ((fun y => F (gradReversalForward y)) = F
      ∧ (∀ g, gradReversalBwd 1 (bwd g) = (-1 : ℝ) • bwd g)
      ∧ (∀ g, HasFDerivAt
          (fun y => -1 * ∑ i, g i * F (gradReversalForward y) i)
          (asMap (gradReversalBwd 1 (bwd g))) x))
    ∧ ¬ RightBackward gradReversalForward (gradReversalBwd 1) x
    ∧ gradReversalBwd 1 h ≠ h := by
  intro F bwd x h
  have hRB : RightBackward F bwd x := fun g => by
    have hfun : (fun y => ∑ i : Fin 2, g i * F y i) = (asMap (bwd g) : (Fin 2 → ℝ) → ℝ) := by
      funext y
      rw [asMap_apply]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← mul_assoc, mul_comm (g i) 2]
    rw [hfun]
    exact (asMap (bwd g)).hasFDerivAt
  have hs : (1 : ℝ) ≠ -1 := ne_of_gt (lt_trans (neg_lt_zero.mpr zero_lt_one) zero_lt_one)
  have hh : h ≠ 0 := fun heq => (one_ne_zero : (1 : ℝ) ≠ 0) (by
    have h0 : h 0 = 0 := congrFun heq 0
    rwa [show h 0 = 1 from if_pos rfl] at h0)
  exact ⟨gradReversal_then_operation F bwd x hRB 1,
    gradReversal_not_rightBackward_identity hs x,
    gradReversal_ne_unreversed hs h hh⟩

end ProvableContracts.Autograd
