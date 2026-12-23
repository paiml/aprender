import ProvableContracts.Theorems.Autograd.Linear
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.NormNum

/-!
# Autograd backward step for `repeat_kv_heads`

Proves that `RepeatKvHeadsBackward::backward` (summing the incoming gradient over all `G` copies
of each KV head) is the right backward step of `repeat_kv_heads` in `aprender-core`
(`nn/transformer/attention_helpers.rs`). Also shows that returning zero or forwarding only copy
`0` fails `RightBackward`.
-/

namespace ProvableContracts.Autograd

/-- Copying each input entry along an equivalence `e : ι × γ ≃ κ` has backward step that sums the
incoming gradient over the copy index `c : γ`. -/
theorem rightBackward_copy {ι γ κ : Type*} [Fintype ι] [Fintype γ] [Fintype κ]
    (e : ι × γ ≃ κ) (x : ι → ℝ) :
    RightBackward (fun y o => y (e.symm o).1) (fun g i => ∑ c : γ, g (e (i, c))) x := by
  refine rightBackward_of_eq fun g y => ?_
  rw [asMap_apply]
  calc
    ∑ o : κ, g o * y (e.symm o).1
        = ∑ p : ι × γ, g (e p) * y p.1 :=
          Fintype.sum_equiv e.symm (fun o => g o * y (e.symm o).1)
            (fun p => g (e p) * y p.1) fun o => by dsimp only; rw [Equiv.apply_symm_apply e o]
    _ = ∑ i : ι, ∑ c : γ, g (e (i, c)) * y i :=
          Fintype.sum_prod_type (fun p : ι × γ => g (e p) * y p.1)
    _ = ∑ i : ι, (∑ c : γ, g (e (i, c))) * y i :=
          Finset.sum_congr rfl fun _ _ => by rw [Finset.sum_mul]

/-- The right backward step of `F` at `x` is unique. -/
theorem rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ]
    {F : (ι → ℝ) → κ → ℝ} {bwd₁ bwd₂ : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h₁ : RightBackward F bwd₁ x) (h₂ : RightBackward F bwd₂ x) (g : κ → ℝ) (j : ι) :
    bwd₁ g j = bwd₂ g j := by
  classical
  have heval : asMap (bwd₁ g) (fun i => if i = j then 1 else 0) =
      asMap (bwd₂ g) (fun i => if i = j then 1 else 0) := by
    rw [(h₁ g).unique (h₂ g)]
  have hsum : ∀ h : ι → ℝ, ∑ i : ι, h i * (if i = j then (1 : ℝ) else 0) = h j := by
    intro _
    rw [Finset.sum_eq_single j]
    · simp
    · intro _ _ hij; simp [hij]
    · intro hj; exact absurd (Finset.mem_univ j) hj
  rw [asMap_apply, asMap_apply, hsum, hsum] at heval
  exact heval

/-- Forward pass `repeat_kv_heads` in `aprender-core` (`nn/transformer/attention_helpers.rs`):
repeats each KV head `G` times along the head axis. Output head `h : Fin (K * G)` reads input
head `(finProdFinEquiv.symm h).1`, because `finProdFinEquiv (k, c)` has value `c + G * k`, which
equals Rust's `kv_h * groups + g`. -/
noncomputable def repeatKv {B K S D : ℕ} (G : ℕ)
    (x : Fin B × Fin K × Fin S × Fin D → ℝ) :
    Fin B × Fin (K * G) × Fin S × Fin D → ℝ :=
  fun (b, h, s, d) => x (b, (finProdFinEquiv.symm h).1, s, d)

/-- Backward pass `RepeatKvHeadsBackward::backward` in `aprender-core`
(`nn/transformer/attention_helpers.rs`): sums the incoming gradient over all `G` copies of each
input KV head `(b, k, s, d)`. -/
noncomputable def repeatKvBackward {B K S D : ℕ} (G : ℕ)
    (g : Fin B × Fin (K * G) × Fin S × Fin D → ℝ) :
    Fin B × Fin K × Fin S × Fin D → ℝ :=
  fun (b, k, s, d) => ∑ c : Fin G, g (b, finProdFinEquiv (k, c), s, d)

/-- `finProdFinEquiv (k, c)` has value `c + G * k`, matching Rust's `kv_h * groups + g`. -/
theorem repeatKv_head_idx {K G : ℕ} (k : Fin K) (c : Fin G) :
    (finProdFinEquiv (k, c) : ℕ) = (k : ℕ) * G + (c : ℕ) := by
  change (c : ℕ) + G * (k : ℕ) = (k : ℕ) * G + (c : ℕ)
  rw [Nat.add_comm, Nat.mul_comm]

private def repeatKvEquiv (B K G S D : ℕ) :
    (Fin B × Fin K × Fin S × Fin D) × Fin G ≃ Fin B × Fin (K * G) × Fin S × Fin D where
  toFun := fun ((b, k, s, d), c) => (b, finProdFinEquiv (k, c), s, d)
  invFun := fun (b, h, s, d) =>
    ((b, (finProdFinEquiv.symm h).1, s, d), (finProdFinEquiv.symm h).2)
  left_inv := by rintro ⟨⟨_, _, _, _⟩, _⟩; dsimp only; rw [Equiv.symm_apply_apply]
  right_inv := by
    rintro ⟨b, h, s, d⟩
    dsimp only
    change (b, finProdFinEquiv (finProdFinEquiv.symm h : Fin K × Fin G), s, d) = (b, h, s, d)
    rw [Equiv.apply_symm_apply]

/-- `repeatKvBackward` is the right backward step of `repeatKv` for all shapes (including zero
dimensions) and every input `x`. -/
theorem repeatKv_backward {B K G S D : ℕ} (x : Fin B × Fin K × Fin S × Fin D → ℝ) :
    RightBackward (repeatKv G) (repeatKvBackward G) x := by
  have hF : repeatKv (B := B) (K := K) (S := S) (D := D) G =
      fun y o => y ((repeatKvEquiv B K G S D).symm o).1 := by
    funext _ o; rcases o with ⟨_, _, _, _⟩; rfl
  have hB : repeatKvBackward (B := B) (K := K) (S := S) (D := D) G =
      fun g i => ∑ c : Fin G, g (repeatKvEquiv B K G S D (i, c)) := by
    funext _ i; rcases i with ⟨_, _, _, _⟩; rfl
  rw [hF, hB]
  exact rightBackward_copy (repeatKvEquiv B K G S D) x

/-- Dropping the backward step (returning zero gradient) is wrong for `repeat_kv_heads`. -/
theorem repeatKv_zero_backward_wrong :
    ¬ RightBackward (repeatKv (B := 1) (K := 1) (S := 1) (D := 1) 2)
        (fun _ _ => 0) (0 : Fin 1 × Fin 1 × Fin 1 × Fin 1 → ℝ) := by
  intro hzero
  have h := rightBackward_unique
    (repeatKv_backward (G := 2) (0 : Fin 1 × Fin 1 × Fin 1 × Fin 1 → ℝ))
    hzero (fun _ => 1) (0, 0, 0, 0)
  simp only [repeatKvBackward, Fin.sum_univ_two] at h
  exact ne_of_gt (add_pos one_pos one_pos) h

/-- Passing back only copy `0` instead of summing over copies is wrong for `repeat_kv_heads`. -/
theorem repeatKv_copy0_backward_wrong :
    ¬ RightBackward (repeatKv (B := 1) (K := 1) (S := 1) (D := 1) 2)
        (fun g (b, k, s, d) => g (b, finProdFinEquiv (k, (0 : Fin 2)), s, d))
        (0 : Fin 1 × Fin 1 × Fin 1 × Fin 1 → ℝ) := by
  intro hcopy0
  have h := rightBackward_unique
    (repeatKv_backward (G := 2) (0 : Fin 1 × Fin 1 × Fin 1 × Fin 1 → ℝ))
    hcopy0 (fun _ => 1) (0, 0, 0, 0)
  simp only [repeatKvBackward, Fin.sum_univ_two] at h
  exact one_ne_zero (add_right_cancel (h.trans (zero_add (1 : ℝ)).symm))

-- Concrete check (`G = 2`): incoming copy gradients `3` and `5` sum to `8` on the input head.
example :
    let g : Fin 1 × Fin (1 * 2) × Fin 1 × Fin 1 → ℝ :=
      fun (_, h, _, _) => if h.val = 0 then 3 else 5
    repeatKvBackward 2 g ((0, 0, 0, 0) : Fin 1 × Fin 1 × Fin 1 × Fin 1) = 8 := by
  intro g
  have h0 : (finProdFinEquiv ((0 : Fin 1), (0 : Fin 2))).val = 0 := rfl
  have h1 : (finProdFinEquiv ((0 : Fin 1), (1 : Fin 2))).val = 1 := rfl
  simp only [repeatKvBackward, Fin.sum_univ_two, g]
  rw [h0, h1, if_pos rfl, if_neg Nat.one_ne_zero]
  norm_num

end ProvableContracts.Autograd
