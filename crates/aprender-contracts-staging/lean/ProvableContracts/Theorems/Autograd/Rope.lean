import ProvableContracts.Theorems.Autograd.Linear
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Rotary position embedding (RoPE): backward step

Proves that `RopeBackward` (applying `rotate_pairs` with `turn = -1`) is the right backward step
of `rotate_pairs` (`turn = 1`) for any real angle tables `c` and `s`, with no unit-circle
hypothesis, both on full pairs `κ × Fin 2` and with leftover odd-head elements `(κ × Fin 2) ⊕ τ`
(allowed by `with_base`). Also refutes applying forward `turn = 1` again and recording no
backward step.
-/

namespace ProvableContracts.Autograd

/-- Models `rotate_pairs` over feature pairs indexed by `κ × Fin 2` (`κ` captures batch, step,
head, and pair index): with `sin' = turn * s k`, pair `k` maps `(x1, x2)` to
`(x1 * c k - x2 * sin', x1 * sin' + x2 * c k)`. Forward uses `turn = 1`; `RopeBackward` uses
`turn = -1`. -/
def ropeRotate {κ : Type*} (turn : ℝ) (c s : κ → ℝ)
    (x : κ × Fin 2 → ℝ) (p : κ × Fin 2) : ℝ :=
  match p.2.val with
  | 0 => x (p.1, 0) * c p.1 - x (p.1, 1) * (turn * s p.1)
  | _ => x (p.1, 0) * (turn * s p.1) + x (p.1, 1) * c p.1

/-- Transpose identity for `rotate_pairs`: the inner product with `ropeRotate 1` equals the inner
product of `ropeRotate (-1)` with `y`, for arbitrary real `c` and `s`. -/
private theorem ropeRotate_sum_eq {κ : Type*} [Fintype κ] (c s : κ → ℝ)
    (g y : κ × Fin 2 → ℝ) :
    ∑ p : κ × Fin 2, g p * ropeRotate 1 c s y p =
      ∑ p : κ × Fin 2, ropeRotate (-1) c s g p * y p := by
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  change g (k, 0) * (y (k, 0) * c k - y (k, 1) * (1 * s k)) +
      g (k, 1) * (y (k, 0) * (1 * s k) + y (k, 1) * c k) =
    (g (k, 0) * c k - g (k, 1) * ((-1) * s k)) * y (k, 0) +
      (g (k, 0) * ((-1) * s k) + g (k, 1) * c k) * y (k, 1)
  ring

/-- `RopeBackward` (`rotate_pairs` with `turn = -1`) is the right backward step of forward
`rotate_pairs` (`turn = 1`) at every input `x` and for arbitrary real tables `c`, `s`. -/
theorem ropeRotate_rightBackward {κ : Type*} [Fintype κ] (c s : κ → ℝ) (x : κ × Fin 2 → ℝ) :
    RightBackward (ropeRotate 1 c s) (ropeRotate (-1) c s) x :=
  rightBackward_of_eq fun g y => by
    rw [asMap_apply]
    exact ropeRotate_sum_eq c s g y

/-- Applying forward `rotate_pairs` (`turn = 1`) again instead of `RopeBackward` (`turn = -1`)
fails `RightBackward` on one pair (`κ = Fin 1`) with `c0 = 0`, `s0 = 1`. -/
theorem ropeRotate_forward_again_wrong :
    ¬ RightBackward
      (ropeRotate 1 (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1))
      (ropeRotate 1 (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1)) 0 := by
  intro hbad
  have h := rightBackward_unique
    (ropeRotate_rightBackward (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1) 0)
    hbad (fun _ => 1) (0, 0)
  change (1 : ℝ) * 0 - 1 * ((-1) * 1) = 1 * 0 - 1 * (1 * 1) at h
  norm_num at h

/-- Recording no backward step (zero gradient), as `rotate_pairs` did before `RopeBackward`,
fails `RightBackward` on one pair (`κ = Fin 1`) with `c0 = 0`, `s0 = 1`. -/
theorem ropeRotate_zero_wrong :
    ¬ RightBackward
      (ropeRotate 1 (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1))
      (fun _ _ => 0) 0 := by
  intro hzero
  have h := rightBackward_unique
    (ropeRotate_rightBackward (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1) 0)
    hzero (fun _ => 1) (0, 0)
  change (1 : ℝ) * 0 - 1 * ((-1) * 1) = 0 at h
  norm_num at h

/-- Models `rotate_pairs` when `with_base` creates an odd head size: pairs in `κ × Fin 2` are
rotated by `ropeRotate`, while leftover trailing elements in `τ` remain `0` in the zero-filled
output buffer (both forward and in `RopeBackward`). -/
def ropeRotateOdd {κ τ : Type*} (turn : ℝ) (c s : κ → ℝ)
    (x : (κ × Fin 2) ⊕ τ → ℝ) : (κ × Fin 2) ⊕ τ → ℝ :=
  Sum.elim (ropeRotate turn c s (x ∘ Sum.inl)) (fun _ => 0)

/-- `RopeBackward` (`ropeRotateOdd (-1)`) is the right backward step of odd-head `rotate_pairs`
(`ropeRotateOdd 1`, allowed by `with_base`) at every input `x` and for arbitrary `c`, `s`. -/
theorem ropeRotateOdd_rightBackward {κ τ : Type*} [Fintype κ] [Fintype τ]
    (c s : κ → ℝ) (x : (κ × Fin 2) ⊕ τ → ℝ) :
    RightBackward (ropeRotateOdd 1 c s) (ropeRotateOdd (-1) c s) x := by
  refine rightBackward_of_eq fun g y => ?_
  rw [asMap_apply, Fintype.sum_sum_type, Fintype.sum_sum_type]
  simp only [ropeRotateOdd, Sum.elim_inl, Sum.elim_inr, mul_zero, zero_mul,
    Finset.sum_const_zero, add_zero]
  exact ropeRotate_sum_eq c s (g ∘ Sum.inl) (y ∘ Sum.inl)

end ProvableContracts.Autograd
