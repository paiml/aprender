import ProvableContracts.Defs.Autograd
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Autograd and Structural Theorems for LoRA and QLoRA Adapters

Proves `RightBackward`, merge/unmerge, `B = 0` initialization, SGD progress, zero-gradient
refutations, and target-module dispatch for `aprender-train`:
- `crates/aprender-train/src/lora/layer/core.rs` (`LoRALayer`)
- `crates/aprender-train/src/lora/qlora.rs` (`QLoRALayer`)
- `crates/aprender-train/src/transformer/attention.rs` (`proj_lora`, `LoRAProjection`,
  `MultiHeadAttentionWithLoRA::from_attention`)
- `crates/aprender-train/src/transformer/model.rs` (`Transformer::forward_hidden_with_lora`)
- `crates/aprender-train/src/train/transformer_trainer/trainer.rs` (`TransformerTrainer::build`)
- `crates/aprender-train/src/autograd/ops/{matmul,basic}.rs` (`MatmulBackward`,
  `MatmulNtBackward`, `AddBackward`, `MulBackward`, `ScaleBackward`, `AddScaledBackward`)

Matrix indexing: a row-major `[rows, cols]` flat `Vec<f32>` is indexed by
`(i, j) : Fin rows × Fin cols`, corresponding to flat index `i.val * cols + j.val`.
-/

namespace ProvableContracts.Autograd

open Finset

section Helpers

/-- Pointwise evaluation of a finite sum of continuous linear maps (`Defs/Autograd.lean`). -/
lemma clm_sum_apply {α ι : Type*} [Fintype ι] (s : Finset α)
    (f : α → (ι → ℝ) →L[ℝ] ℝ) (v : ι → ℝ) :
    (∑ a ∈ s, f a) v = ∑ a ∈ s, f a v := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, ContinuousLinearMap.add_apply, ih]

/-- Evaluation of `asMap` (`Defs/Autograd.lean`): `asMap g v = ∑ j, g j * v j`. -/
lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by
  rw [asMap, clm_sum_apply]
  refine Finset.sum_congr rfl fun _ _ => ?_
  rw [ContinuousLinearMap.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]

/-- Fréchet derivative of `y ↦ ∑ j, v j * y j` as `asMap v` (`Defs/Autograd.lean`). -/
lemma hasFDerivAt_sum_mul {ι : Type*} [Fintype ι] (v x : ι → ℝ) :
    HasFDerivAt (fun y : ι → ℝ => ∑ j, v j * y j) (asMap v) x := by
  have h : (fun y : ι → ℝ => ∑ j, v j * y j) = fun y => asMap v y := by
    funext y; rw [asMap_apply]
  rw [h]
  exact (asMap v).hasFDerivAt

/-- Fréchet derivative of `y ↦ c + ∑ j, v j * y j` as `asMap v` (`Defs/Autograd.lean`). -/
lemma hasFDerivAt_const_add_sum_mul {ι : Type*} [Fintype ι] (c : ℝ) (v x : ι → ℝ) :
    HasFDerivAt (fun y : ι → ℝ => c + ∑ j, v j * y j) (asMap v) x :=
  (hasFDerivAt_sum_mul v x).const_add c

/-- Refutation helper for `RightBackward` (`Defs/Autograd.lean`): differing at one `(g, j)`
    from a proved `RightBackward` refutes `wrong`. -/
lemma not_rightBackward_of_ne {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    {F : (ι → ℝ) → κ → ℝ} {bwd wrong : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h : RightBackward F bwd x) (g : κ → ℝ) (j : ι) (hne : bwd g j ≠ wrong g j) :
    ¬ RightBackward F wrong x := by
  intro hw
  have heq : asMap (bwd g) = asMap (wrong g) := (h g).unique (hw g)
  have hv : asMap (bwd g) (fun k => if k = j then (1 : ℝ) else 0) =
      asMap (wrong g) (fun k => if k = j then (1 : ℝ) else 0) := by
    rw [heq]
  rw [asMap_apply, asMap_apply] at hv
  exact hne (by simpa using hv)

example : ¬ RightBackward (fun y : Fin 1 → ℝ => fun _ : Fin 1 => y 0)
    (fun _ _ => 0) (fun _ => 1) := by
  have hF : RightBackward (fun y : Fin 1 → ℝ => fun _ : Fin 1 => y 0)
      (fun g _ => g 0) (fun _ => 1) := by
    intro g
    have hfun : (fun y : Fin 1 → ℝ => ∑ i : Fin 1, g i * y 0) =
        fun y : Fin 1 → ℝ => ∑ j : Fin 1, (fun _ : Fin 1 => g 0) j * y j := by
      funext y; simp only [Fin.sum_univ_one]
    rw [hfun]
    exact hasFDerivAt_sum_mul _ _
  exact not_rightBackward_of_ne hF (fun _ => 1) 0 (by norm_num)

/-- Scalar `1 × 1` unit matrix `[[1]]` used in concrete witnesses (`lora/layer/core.rs`). -/
def unitMat1 : Fin 1 × Fin 1 → ℝ := fun _ => 1

/-- Scalar `1`-vector `[1]` used in concrete witnesses (`lora/layer/core.rs`). -/
def unitVec1 : Fin 1 → ℝ := fun _ => 1

end Helpers

/-! ## 1. LoRALayer and QLoRALayer (`lora/layer/core.rs`, `lora/qlora.rs`) -/

section LoRA

/-- `LoRALayer::forward` (`lora/layer/core.rs`) and `QLoRALayer::forward` (`lora/qlora.rs`,
    with dequantized base `W` and `δ = 1`): `W : [d_out, d_in]`, `A : [r, d_in]`,
    `B : [d_out, r]` (`(i, j)` = flat `i * cols + j`), inverted-dropout mask `δ`. -/
def loraForward {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  fun i => (∑ j : Fin d_in, W (i, j) * x j) +
    s * ∑ k : Fin r, B (i, k) * ∑ j : Fin d_in, A (k, j) * (δ j * x j)

/-- Backward for `A` in `LoRALayer::forward` (`lora/layer/core.rs`) via `AddBackward`,
    `ScaleBackward` (`autograd/ops/basic.rs`) and `MatmulBackward` (`autograd/ops/matmul.rs`).
    `(k, j)` = flat `k * d_in + j`. -/
def loraBwdA {d_out d_in r : ℕ}
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin r × Fin d_in → ℝ :=
  fun (k, j) => (∑ i : Fin d_out, B (i, k) * (s * g i)) * (δ j * x j)

/-- Backward for `B` in `LoRALayer::forward` (`lora/layer/core.rs`) via `AddBackward`,
    `ScaleBackward` (`autograd/ops/basic.rs`) and `MatmulBackward` (`autograd/ops/matmul.rs`).
    `(i, k)` = flat `i * r + k`. -/
def loraBwdB {d_out d_in r : ℕ}
    (A : Fin r × Fin d_in → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin d_out × Fin r → ℝ :=
  fun (i, k) => (s * g i) * ∑ j : Fin d_in, A (k, j) * (δ j * x j)

/-- Backward for `x` in `LoRALayer::forward` (`lora/layer/core.rs`) via `AddBackward`,
    `ScaleBackward`, `MulBackward` (`autograd/ops/basic.rs`) and `MatmulBackward`
    (`autograd/ops/matmul.rs`). -/
def loraBwdX {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin d_in → ℝ :=
  fun j => (∑ i : Fin d_out, W (i, j) * g i) +
    (∑ k : Fin r, A (k, j) * ∑ i : Fin d_out, B (i, k) * (s * g i)) * δ j

/-- `LoRALayer::forward` (`lora/layer/core.rs`) and `QLoRALayer::forward` (`lora/qlora.rs`,
    `δ = 1`): composed backward for `A` is `RightBackward`. -/
theorem lora_backward_A {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ) :
    RightBackward (fun A' => loraForward W A' B s δ x) (loraBwdA B s δ x) A := by
  intro g
  have hfun : (fun A' => ∑ i, g i * loraForward W A' B s δ x i) =
      fun A' => (∑ i, g i * ∑ j, W (i, j) * x j) + ∑ p, loraBwdA B s δ x g p * A' p := by
    funext A'
    simp only [loraForward, loraBwdA, mul_add, Finset.sum_add_distrib]
    congr 1
    rw [Fintype.sum_prod_type]
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun _ _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_const_add_sum_mul _ _ _

/-- `LoRALayer::forward` (`lora/layer/core.rs`) and `QLoRALayer::forward` (`lora/qlora.rs`,
    `δ = 1`): composed backward for `B` is `RightBackward`. -/
theorem lora_backward_B {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ) :
    RightBackward (fun B' => loraForward W A B' s δ x) (loraBwdB A s δ x) B := by
  intro g
  have hfun : (fun B' => ∑ i, g i * loraForward W A B' s δ x i) =
      fun B' => (∑ i, g i * ∑ j, W (i, j) * x j) + ∑ p, loraBwdB A s δ x g p * B' p := by
    funext B'
    simp only [loraForward, loraBwdB, mul_add, Finset.sum_add_distrib]
    congr 1
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun _ _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_const_add_sum_mul _ _ _

/-- `LoRALayer::forward` (`lora/layer/core.rs`) and `QLoRALayer::forward` (`lora/qlora.rs`,
    `δ = 1`): composed backward for `x` is `RightBackward`. -/
theorem lora_backward_x {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ) :
    RightBackward (fun x' => loraForward W A B s δ x') (loraBwdX W A B s δ) x := by
  intro g
  have hfun : (fun x' => ∑ i, g i * loraForward W A B s δ x' i) =
      fun x' => ∑ j, loraBwdX W A B s δ g j * x' j := by
    funext x'
    simp only [loraForward, loraBwdX, mul_add, add_mul, Finset.sum_add_distrib]
    congr 1
    · simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    · simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
        Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_sum_mul _ _

end LoRA

/-! ## 2. Sequence projections: `proj_lora` and `LoRAProjection` (`transformer/attention.rs`) -/

section AttentionProjections

/-- `proj_lora` (`transformer/attention.rs`) via `matmul_nt` (`autograd/ops/matmul.rs`) and
    `add_scaled` (`autograd/ops/basic.rs`): `X, δ : [seq, d_in]`, `W : [d_out, d_in]`,
    `A : [r, d_in]`, `B : [d_out, r]`, output `[seq, d_out]` (`(row, col)` = row-major). -/
def projLoraForward {seq d_in d_out r : ℕ}
    (X δ : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ)
    (A : Fin r × Fin d_in → ℝ) (B : Fin d_out × Fin r → ℝ) (s : ℝ) :
    Fin seq × Fin d_out → ℝ :=
  fun (t, u) => (∑ j : Fin d_in, X (t, j) * W (u, j)) +
    s * ∑ k : Fin r, (∑ j : Fin d_in, (δ (t, j) * X (t, j)) * A (k, j)) * B (u, k)

/-- Backward for `A` in `proj_lora` (`transformer/attention.rs`) via `AddScaledBackward` and
    `MatmulNtBackward` (`autograd/ops/{basic,matmul}.rs`). `(k, j)` = flat `k * d_in + j`. -/
def projLoraBwdA {seq d_in d_out r : ℕ}
    (X δ : Fin seq × Fin d_in → ℝ) (B : Fin d_out × Fin r → ℝ) (s : ℝ)
    (g : Fin seq × Fin d_out → ℝ) : Fin r × Fin d_in → ℝ :=
  fun (k, j) =>
    ∑ t : Fin seq, (∑ u : Fin d_out, (s * g (t, u)) * B (u, k)) * (δ (t, j) * X (t, j))

/-- Backward for `B` in `proj_lora` (`transformer/attention.rs`) via `AddScaledBackward` and
    `MatmulNtBackward` (`autograd/ops/{basic,matmul}.rs`). `(u, k)` = flat `u * r + k`. -/
def projLoraBwdB {seq d_in d_out r : ℕ}
    (X δ : Fin seq × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ) (s : ℝ)
    (g : Fin seq × Fin d_out → ℝ) : Fin d_out × Fin r → ℝ :=
  fun (u, k) => ∑ t : Fin seq, (s * g (t, u)) * ∑ j : Fin d_in, (δ (t, j) * X (t, j)) * A (k, j)

/-- Backward for `X` in `proj_lora` (`transformer/attention.rs`) via `AddScaledBackward`,
    `MatmulNtBackward`, and `MulBackward` (`autograd/ops/{basic,matmul}.rs`).
    `(t, j)` = flat `t * d_in + j`. -/
def projLoraBwdX {seq d_in d_out r : ℕ}
    (δ : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ)
    (A : Fin r × Fin d_in → ℝ) (B : Fin d_out × Fin r → ℝ) (s : ℝ)
    (g : Fin seq × Fin d_out → ℝ) : Fin seq × Fin d_in → ℝ :=
  fun (t, j) => (∑ u : Fin d_out, g (t, u) * W (u, j)) +
    (∑ k : Fin r, (∑ u : Fin d_out, (s * g (t, u)) * B (u, k)) * A (k, j)) * δ (t, j)

/-- `proj_lora` (`transformer/attention.rs`): backward for `A` over a sequence is
    `RightBackward`. -/
theorem proj_lora_backward_A {seq d_in d_out r : ℕ}
    (X δ : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ)
    (A : Fin r × Fin d_in → ℝ) (B : Fin d_out × Fin r → ℝ) (s : ℝ) :
    RightBackward (fun A' => projLoraForward X δ W A' B s) (projLoraBwdA X δ B s) A := by
  intro g
  have hfun : (fun A' => ∑ p, g p * projLoraForward X δ W A' B s p) =
      fun A' => (∑ t, ∑ u, g (t, u) * ∑ j, X (t, j) * W (u, j)) +
        ∑ p, projLoraBwdA X δ B s g p * A' p := by
    funext A'
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    simp only [projLoraForward, projLoraBwdA, mul_add, Finset.sum_add_distrib]
    congr 1
    simp only [Finset.mul_sum, Finset.sum_mul]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_comm).trans ?_
    rw [Finset.sum_comm]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_const_add_sum_mul _ _ _

/-- `proj_lora` (`transformer/attention.rs`): backward for `B` over a sequence is
    `RightBackward`. -/
theorem proj_lora_backward_B {seq d_in d_out r : ℕ}
    (X δ : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ)
    (A : Fin r × Fin d_in → ℝ) (B : Fin d_out × Fin r → ℝ) (s : ℝ) :
    RightBackward (fun B' => projLoraForward X δ W A B' s) (projLoraBwdB X δ A s) B := by
  intro g
  have hfun : (fun B' => ∑ p, g p * projLoraForward X δ W A B' s p) =
      fun B' => (∑ t, ∑ u, g (t, u) * ∑ j, X (t, j) * W (u, j)) +
        ∑ p, projLoraBwdB X δ A s g p * B' p := by
    funext B'
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    simp only [projLoraForward, projLoraBwdB, mul_add, Finset.sum_add_distrib]
    congr 1
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_const_add_sum_mul _ _ _

/-- `proj_lora` (`transformer/attention.rs`): backward for `X` over a sequence is
    `RightBackward`. -/
theorem proj_lora_backward_x {seq d_in d_out r : ℕ}
    (X δ : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ)
    (A : Fin r × Fin d_in → ℝ) (B : Fin d_out × Fin r → ℝ) (s : ℝ) :
    RightBackward (fun X' => projLoraForward X' δ W A B s) (projLoraBwdX δ W A B s) X := by
  intro g
  have hfun : (fun X' => ∑ p, g p * projLoraForward X' δ W A B s p) =
      fun X' => ∑ p, projLoraBwdX δ W A B s g p * X' p := by
    funext X'
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun _ _ => ?_
    simp only [projLoraForward, projLoraBwdX, mul_add, add_mul, Finset.sum_add_distrib]
    congr 1
    · simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    · simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
        Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_sum_mul _ _

/-- Each row `t` of `proj_lora` (`transformer/attention.rs`) equals `LoRALayer::forward`
    (`lora/layer/core.rs`) on row `t` of `X` and `δ`. -/
theorem proj_lora_row_eq_lora {seq d_in d_out r : ℕ}
    (X δ : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ)
    (A : Fin r × Fin d_in → ℝ) (B : Fin d_out × Fin r → ℝ) (s : ℝ)
    (t : Fin seq) (u : Fin d_out) :
    projLoraForward X δ W A B s (t, u) =
      loraForward W A B s (fun j => δ (t, j)) (fun j => X (t, j)) u := by
  simp only [projLoraForward, loraForward]
  congr 1
  · exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  · congr 1
    refine Finset.sum_congr rfl fun _ _ => ?_
    rw [mul_comm]
    congr 1
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- `LoRAProjection::forward` (`transformer/attention.rs`): `X W + s * (X A) B` with
    `X : [seq, d_in]`, `W : [d_in, d_out]`, `A : [d_in, r]`, `B : [r, d_out]` (row-major). -/
def loraProjForward {seq d_in d_out r : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (W : Fin d_in × Fin d_out → ℝ)
    (A : Fin d_in × Fin r → ℝ) (B : Fin r × Fin d_out → ℝ) (s : ℝ) :
    Fin seq × Fin d_out → ℝ :=
  fun (t, u) => (∑ j : Fin d_in, X (t, j) * W (j, u)) +
    s * ∑ k : Fin r, (∑ j : Fin d_in, X (t, j) * A (j, k)) * B (k, u)

/-- Backward for `A` in `LoRAProjection::forward` (`transformer/attention.rs`) via
    `AddScaledBackward` and `MatmulBackward`. `(j, k)` = flat `j * r + k`. -/
def loraProjBwdA {seq d_in d_out r : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (B : Fin r × Fin d_out → ℝ) (s : ℝ)
    (g : Fin seq × Fin d_out → ℝ) : Fin d_in × Fin r → ℝ :=
  fun (j, k) => ∑ t : Fin seq, X (t, j) * ∑ u : Fin d_out, (s * g (t, u)) * B (k, u)

/-- Backward for `B` in `LoRAProjection::forward` (`transformer/attention.rs`) via
    `AddScaledBackward` and `MatmulBackward`. `(k, u)` = flat `k * d_out + u`. -/
def loraProjBwdB {seq d_in d_out r : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (A : Fin d_in × Fin r → ℝ) (s : ℝ)
    (g : Fin seq × Fin d_out → ℝ) : Fin r × Fin d_out → ℝ :=
  fun (k, u) => ∑ t : Fin seq, (∑ j : Fin d_in, X (t, j) * A (j, k)) * (s * g (t, u))

/-- Backward for `X` in `LoRAProjection::forward` (`transformer/attention.rs`) via
    `AddScaledBackward` and `MatmulBackward`. `(t, j)` = flat `t * d_in + j`. -/
def loraProjBwdX {seq d_in d_out r : ℕ}
    (W : Fin d_in × Fin d_out → ℝ) (A : Fin d_in × Fin r → ℝ)
    (B : Fin r × Fin d_out → ℝ) (s : ℝ)
    (g : Fin seq × Fin d_out → ℝ) : Fin seq × Fin d_in → ℝ :=
  fun (t, j) => (∑ u : Fin d_out, g (t, u) * W (j, u)) +
    ∑ k : Fin r, (∑ u : Fin d_out, (s * g (t, u)) * B (k, u)) * A (j, k)

/-- `LoRAProjection::forward` (`transformer/attention.rs`): backward for `A` is
    `RightBackward`. -/
theorem loraProj_backward_A {seq d_in d_out r : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (W : Fin d_in × Fin d_out → ℝ)
    (A : Fin d_in × Fin r → ℝ) (B : Fin r × Fin d_out → ℝ) (s : ℝ) :
    RightBackward (fun A' => loraProjForward X W A' B s) (loraProjBwdA X B s) A := by
  intro g
  have hfun : (fun A' => ∑ p, g p * loraProjForward X W A' B s p) =
      fun A' => (∑ t, ∑ u, g (t, u) * ∑ j, X (t, j) * W (j, u)) +
        ∑ p, loraProjBwdA X B s g p * A' p := by
    funext A'
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    simp only [loraProjForward, loraProjBwdA, mul_add, Finset.sum_add_distrib]
    congr 1
    simp only [Finset.mul_sum, Finset.sum_mul]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_comm).trans ?_
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    rw [Finset.sum_comm]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_const_add_sum_mul _ _ _

/-- `LoRAProjection::forward` (`transformer/attention.rs`): backward for `B` is
    `RightBackward`. -/
theorem loraProj_backward_B {seq d_in d_out r : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (W : Fin d_in × Fin d_out → ℝ)
    (A : Fin d_in × Fin r → ℝ) (B : Fin r × Fin d_out → ℝ) (s : ℝ) :
    RightBackward (fun B' => loraProjForward X W A B' s) (loraProjBwdB X A s) B := by
  intro g
  have hfun : (fun B' => ∑ p, g p * loraProjForward X W A B' s p) =
      fun B' => (∑ t, ∑ u, g (t, u) * ∑ j, X (t, j) * W (j, u)) +
        ∑ p, loraProjBwdB X A s g p * B' p := by
    funext B'
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    simp only [loraProjForward, loraProjBwdB, mul_add, Finset.sum_add_distrib]
    congr 1
    simp only [Finset.mul_sum, Finset.sum_mul]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    rw [Finset.sum_comm]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_const_add_sum_mul _ _ _

/-- `LoRAProjection::forward` (`transformer/attention.rs`): backward for `X` is
    `RightBackward`. -/
theorem loraProj_backward_x {seq d_in d_out r : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (W : Fin d_in × Fin d_out → ℝ)
    (A : Fin d_in × Fin r → ℝ) (B : Fin r × Fin d_out → ℝ) (s : ℝ) :
    RightBackward (fun X' => loraProjForward X' W A B s) (loraProjBwdX W A B s) X := by
  intro g
  have hfun : (fun X' => ∑ p, g p * loraProjForward X' W A B s p) =
      fun X' => ∑ p, loraProjBwdX W A B s g p * X' p := by
    funext X'
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun _ _ => ?_
    simp only [loraProjForward, loraProjBwdX, mul_add, add_mul, Finset.sum_add_distrib]
    congr 1
    · simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    · simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
        Finset.sum_congr rfl fun _ _ => by ring
  rw [hfun]
  exact hasFDerivAt_sum_mul _ _

end AttentionProjections

/-! ## 3. `MultiHeadAttentionWithLoRA::from_attention` (`transformer/attention.rs`) -/

section FromAttention

/-- Matrix transpose (`transposed` in `transformer/attention.rs` after repair). -/
def matTranspose {m n : ℕ} (W : Fin m × Fin n → ℝ) : Fin n × Fin m → ℝ :=
  fun (j, i) => W (i, j)

/-- Base attention projection `matmul_nt` (`autograd/ops/matmul.rs`, called in
    `MultiHeadAttention::forward` in `transformer/attention.rs`): `X W^T`. -/
def matmulNt {seq d_in d_out : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ) : Fin seq × Fin d_out → ℝ :=
  fun (t, u) => ∑ j : Fin d_in, X (t, j) * W (u, j)

/-- `MultiHeadAttentionWithLoRA::from_attention` (`transformer/attention.rs`, repaired):
    with `B = 0` and transposed weight, `LoRAProjection::forward` equals `X W^T`. -/
theorem from_attention_transposed_eq_base {seq d_in d_out r : ℕ}
    (X : Fin seq × Fin d_in → ℝ) (W : Fin d_out × Fin d_in → ℝ)
    (A : Fin d_in × Fin r → ℝ) (B : Fin r × Fin d_out → ℝ) (s : ℝ)
    (hB : B = 0) :
    loraProjForward X (matTranspose W) A B s = matmulNt X W := by
  subst hB
  funext ⟨t, u⟩
  simp [loraProjForward, matTranspose, matmulNt]

example :
    let X : Fin 1 × Fin 2 → ℝ := fun p => if p.2.val = 0 then 1 else 2
    let W : Fin 2 × Fin 2 → ℝ := fun p =>
      if p.1.val = 0 then (if p.2.val = 0 then 1 else 2) else (if p.2.val = 0 then 3 else 4)
    let A : Fin 2 × Fin 1 → ℝ := fun _ => 5
    loraProjForward X (matTranspose W) A 0 2 = matmulNt X W :=
  from_attention_transposed_eq_base _ _ _ 0 2 rfl

/-- Witness input `X = [1, 0]` for `MultiHeadAttentionWithLoRA::from_attention`
    (`transformer/attention.rs`). -/
def attnWitnessX : Fin 1 × Fin 2 → ℝ :=
  fun p => if p.2.val = 0 then 1 else 0

/-- Witness weight `W = [[1, 2], [3, 4]]` for `MultiHeadAttentionWithLoRA::from_attention`
    (`transformer/attention.rs`). -/
def attnWitnessW : Fin 2 × Fin 2 → ℝ :=
  fun p => if p.1.val = 0 then (if p.2.val = 0 then 1 else 2)
    else (if p.2.val = 0 then 3 else 4)

/-- `MultiHeadAttentionWithLoRA::from_attention` (`transformer/attention.rs`, old code):
    untransposed `W` gives `2` instead of `3` on a `2 × 2` weight matrix. -/
theorem from_attention_untransposed_wrong :
    loraProjForward attnWitnessX attnWitnessW (0 : Fin 2 × Fin 1 → ℝ) 0 1 (0, 1) = 2 ∧
      matmulNt attnWitnessX attnWitnessW (0, 1) = 3 ∧
      loraProjForward attnWitnessX attnWitnessW (0 : Fin 2 × Fin 1 → ℝ) 0 1 (0, 1) ≠
        matmulNt attnWitnessX attnWitnessW (0, 1) := by
  have h0 : ∀ a b : ℝ, (if (0 : Fin 2).val = 0 then a else b) = a := fun _ _ => rfl
  have h1 : ∀ a b : ℝ, (if (1 : Fin 2).val = 0 then a else b) = b := fun _ _ => rfl
  have hl :
      loraProjForward attnWitnessX attnWitnessW (0 : Fin 2 × Fin 1 → ℝ) 0 1 (0, 1) = 2 := by
    simp only [attnWitnessX, attnWitnessW, loraProjForward, Fin.sum_univ_two, Fin.sum_univ_one,
      Pi.zero_apply, h0, h1]
    norm_num
  have hr : matmulNt attnWitnessX attnWitnessW (0, 1) = 3 := by
    simp only [attnWitnessX, attnWitnessW, matmulNt, Fin.sum_univ_two, h0, h1]
    norm_num
  refine ⟨hl, hr, ?_⟩
  rw [hl, hr]; norm_num

end FromAttention

/-! ## 4. Merge and Unmerge (`lora/layer/core.rs`, `lora/qlora.rs`) -/

section Merge

/-- Merged weight `W + s B A` (`LoRALayer::merge` in `lora/layer/core.rs`,
    `QLoRALayer::merge_to_f32` in `lora/qlora.rs` for dequantized `W`).
    `(i, j)` = flat `i * d_in + j`. -/
def loraMerge {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) : Fin d_out × Fin d_in → ℝ :=
  fun (i, j) => W (i, j) + s * ∑ k : Fin r, B (i, k) * A (k, j)

/-- Unmerged weight `W' - s B A` (`LoRALayer::unmerge` in `lora/layer/core.rs`). -/
def loraUnmerge {d_out d_in r : ℕ}
    (W' : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) : Fin d_out × Fin d_in → ℝ :=
  fun (i, j) => W' (i, j) - s * ∑ k : Fin r, B (i, k) * A (k, j)

/-- `LoRALayer::merge` (`lora/layer/core.rs`, eval `δ = 1`) and `QLoRALayer::merge_to_f32`
    (`lora/qlora.rs`, `W` arbitrary dequantized base): `(W + s B A) x = W x + s B (A x)`.
    In training mode with dropout (`δ ≠ 1`), `W x + s B (A (δ ⊙ x))` differs from `(W+sBA)x`. -/
theorem lora_merge_forward_eq {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (x : Fin d_in → ℝ) :
    (fun i => ∑ j : Fin d_in, loraMerge W A B s (i, j) * x j) =
      loraForward W A B s (fun _ => 1) x := by
  funext i
  simp only [loraMerge, loraForward, add_mul, Finset.sum_add_distrib, one_mul]
  congr 1
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- `LoRALayer::unmerge` after `LoRALayer::merge` (`lora/layer/core.rs`) restores `W`. -/
theorem lora_unmerge_merge {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) :
    loraUnmerge (loraMerge W A B s) A B s = W := by
  funext ⟨i, j⟩
  simp only [loraUnmerge, loraMerge]
  ring

end Merge

/-! ## 5. Initialization `B = 0`, SGD Progress, and Zero-Gradient Trap -/

section StartAndSGD

/-- `LoRALayer::new` (`lora/layer/core.rs`), `QLoRALayer::new` (`lora/qlora.rs`):
    at `B = 0`, forward output equals `W x`. -/
theorem lora_start_output {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ) (hB : B = 0) :
    loraForward W A B s δ x = fun i => ∑ j : Fin d_in, W (i, j) * x j := by
  subst hB; funext i; simp [loraForward]

example :
    loraForward (fun _ : Fin 1 × Fin 1 => (3 : ℝ)) (fun _ : Fin 1 × Fin 1 => (2 : ℝ))
      (0 : Fin 1 × Fin 1 → ℝ) 1 (fun _ => 1) (fun _ => 4) =
      fun i => ∑ j : Fin 1, (fun _ : Fin 1 × Fin 1 => (3 : ℝ)) (i, j) * (fun _ => 4) j :=
  lora_start_output _ _ 0 1 _ _ rfl

/-- `LoRALayer::new` (`lora/layer/core.rs`): at `B = 0`, the backward for `A` is zero. -/
theorem lora_start_backward_A_zero {d_out d_in r : ℕ}
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ) (g : Fin d_out → ℝ)
    (hB : B = 0) :
    loraBwdA B s δ x g = 0 := by
  subst hB; funext ⟨k, j⟩; simp [loraBwdA]

example :
    loraBwdA (0 : Fin 1 × Fin 1 → ℝ) 1 (fun _ : Fin 1 => (1 : ℝ))
      (fun _ => 4) (fun _ => 5) = 0 :=
  lora_start_backward_A_zero 0 1 _ _ _ rfl

/-- One SGD step with weight decay `wd` and learning rate `lr` (`optim/sgd.rs`,
    `optim/adamw.rs`). -/
def sgdDecayStep {ι : Type*} (lr wd : ℝ) (θ grad : ι → ℝ) : ι → ℝ :=
  fun i => (1 - lr * wd) * θ i - lr * grad i

/-- Iterated `n`-step SGD with weight decay state machine (`optim/sgd.rs`, `optim/adamw.rs`). -/
def sgdDecayIter {ι : Type*} (lr wd : ℝ) (grads : ℕ → ι → ℝ) : ℕ → (ι → ℝ) → (ι → ℝ)
  | 0, θ => θ
  | n + 1, θ => sgdDecayStep lr wd (sgdDecayIter lr wd grads n θ) (grads n)

private lemma sum_mul_self_pos {ι : Type*} [Fintype ι] {f : ι → ℝ} {a : ι}
    (ha : f a ≠ 0) : 0 < ∑ t : ι, f t * f t :=
  lt_of_lt_of_le (mul_self_pos.mpr ha)
    (Finset.single_le_sum (fun t _ => mul_self_nonneg (f t)) (Finset.mem_univ a))

/-- General step from `LoRALayer::new` (`lora/layer/core.rs`, `B = 0`) under one SGD step
    (`optim/sgd.rs`, `sgdDecayStep lr wd 0 (loraBwdB A s δ x g)`): for all sizes, if
    - `hs : s ≠ 0` (when `s = 0`, the LoRA branch is scaled out and gets zero gradient),
    - `hlr : lr ≠ 0` (when `lr = 0`, SGD leaves `B = 0`),
    - `hg : g i ≠ 0` (when `g i = 0`, row `i` receives no upstream signal), and
    - `hAx : (∑ j, A (k, j) * (δ j * x j)) ≠ 0` (when the rank-`k` projection of `δ ⊙ x` is zero
      — e.g. `x = 0`, `δ = 0`, or `A = 0` as in `LoRALayer::new` at `r = 1, d_in = 1` where
      `sin(0) = 0` — then `grad_B (i, k) = 0`),
    then `grad_B (i, k) ≠ 0`, `B₁ (i, k) ≠ 0`, the forward output at row `i` changes from the
    `B = 0` start, and `grad_A` at `B₁` is non-zero at some `(k, j)`. -/
theorem lora_start_sgd_step_progress {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (s lr wd : ℝ) (δ x : Fin d_in → ℝ) (g : Fin d_out → ℝ)
    (i : Fin d_out) (k : Fin r)
    (hs : s ≠ 0) (hlr : lr ≠ 0) (hg : g i ≠ 0)
    (hAx : (∑ j : Fin d_in, A (k, j) * (δ j * x j)) ≠ 0) :
    loraBwdB A s δ x g (i, k) ≠ 0 ∧
      sgdDecayStep lr wd 0 (loraBwdB A s δ x g) (i, k) ≠ 0 ∧
      loraForward W A (sgdDecayStep lr wd 0 (loraBwdB A s δ x g)) s δ x i ≠
        loraForward W A 0 s δ x i ∧
      ∃ j : Fin d_in,
        loraBwdA (sgdDecayStep lr wd 0 (loraBwdB A s δ x g)) s δ x g (k, j) ≠ 0 := by
  let h : Fin r → ℝ := fun k' => ∑ j : Fin d_in, A (k', j) * (δ j * x j)
  have hB1 : ∀ p, sgdDecayStep lr wd 0 (loraBwdB A s δ x g) p =
      -(lr * loraBwdB A s δ x g p) := by
    intro p; simp only [sgdDecayStep, Pi.zero_apply]; ring
  have hgradB : loraBwdB A s δ x g (i, k) ≠ 0 :=
    mul_ne_zero (mul_ne_zero hs hg) hAx
  have hB1_ne : sgdDecayStep lr wd 0 (loraBwdB A s δ x g) (i, k) ≠ 0 := by
    rw [hB1]
    exact neg_ne_zero.mpr (mul_ne_zero hlr hgradB)
  have hout : loraForward W A (sgdDecayStep lr wd 0 (loraBwdB A s δ x g)) s δ x i ≠
      loraForward W A 0 s δ x i := by
    intro heq
    have h0 := congr_fun (lora_start_output W A 0 s δ x rfl) i
    rw [h0] at heq
    simp only [loraForward] at heq
    have hz : s * ∑ k' : Fin r,
        sgdDecayStep lr wd 0 (loraBwdB A s δ x g) (i, k') * h k' = 0 := by
      calc s * ∑ k' : Fin r, sgdDecayStep lr wd 0 (loraBwdB A s δ x g) (i, k') * h k'
          = ((∑ j : Fin d_in, W (i, j) * x j) + s * ∑ k' : Fin r,
              sgdDecayStep lr wd 0 (loraBwdB A s δ x g) (i, k') * h k') -
              ∑ j : Fin d_in, W (i, j) * x j := by ring
        _ = (∑ j : Fin d_in, W (i, j) * x j) - ∑ j : Fin d_in, W (i, j) * x j := by
          dsimp only [h]; rw [heq]
        _ = 0 := sub_self _
    have hsum_k : s * ∑ k' : Fin r,
        sgdDecayStep lr wd 0 (loraBwdB A s δ x g) (i, k') * h k' =
        -(lr * (s * s) * g i) * ∑ k' : Fin r, h k' * h k' := by
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k' _ => ?_
      rw [hB1]
      simp only [loraBwdB, h]
      ring
    rw [hsum_k] at hz
    have hne : -(lr * (s * s) * g i) * ∑ k' : Fin r, h k' * h k' ≠ 0 :=
      mul_ne_zero (neg_ne_zero.mpr (mul_ne_zero (mul_ne_zero hlr (mul_ne_zero hs hs)) hg))
        (ne_of_gt (sum_mul_self_pos hAx))
    exact hne hz
  have hgradA : ∃ j : Fin d_in,
      loraBwdA (sgdDecayStep lr wd 0 (loraBwdB A s δ x g)) s δ x g (k, j) ≠ 0 := by
    have hex : ∃ j : Fin d_in, δ j * x j ≠ 0 := by
      by_contra hall
      apply hAx
      refine Finset.sum_eq_zero fun j _ => ?_
      have hdj : δ j * x j = 0 := by
        by_contra hne
        exact hall ⟨j, hne⟩
      rw [hdj, mul_zero]
    rcases hex with ⟨j, hdx⟩
    refine ⟨j, ?_⟩
    have hsum_i : loraBwdA (sgdDecayStep lr wd 0 (loraBwdB A s δ x g)) s δ x g (k, j) =
        (-(lr * (s * s) * h k) * ∑ i' : Fin d_out, g i' * g i') * (δ j * x j) := by
      simp only [loraBwdA]
      congr 1
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i' _ => ?_
      rw [hB1]
      simp only [loraBwdB, h]
      ring
    rw [hsum_i]
    exact mul_ne_zero
      (mul_ne_zero (neg_ne_zero.mpr (mul_ne_zero (mul_ne_zero hlr (mul_ne_zero hs hs)) hAx))
        (ne_of_gt (sum_mul_self_pos hg)))
      hdx
  exact ⟨hgradB, hB1_ne, hout, hgradA⟩

-- Shape `d_out = 1, d_in = 2, r = 1`: `LoRALayer::new` sets `A[0,0] = sin(0)*0.01 = 0` and
-- `A[0,1] = sin(0.1)*0.01 ≠ 0`, so `A` is non-zero (unlike `1 × 1` where `A = 0`).
example :
    let W : Fin 1 × Fin 2 → ℝ := fun p => if p.2.val = 0 then 2 else 3
    let A : Fin 1 × Fin 2 → ℝ := fun p => if p.2.val = 0 then 0 else 1 / 1000
    let δ : Fin 2 → ℝ := fun _ => 1
    let x : Fin 2 → ℝ := fun j => if j.val = 0 then 1 else 2
    let g : Fin 1 → ℝ := fun _ => 1
    loraBwdB A 1 δ x g (0, 0) ≠ 0 ∧
      sgdDecayStep (1 / 10) 0 0 (loraBwdB A 1 δ x g) (0, 0) ≠ 0 ∧
      loraForward W A (sgdDecayStep (1 / 10) 0 0 (loraBwdB A 1 δ x g)) 1 δ x 0 ≠
        loraForward W A 0 1 δ x 0 ∧
      ∃ j : Fin 2,
        loraBwdA (sgdDecayStep (1 / 10) 0 0 (loraBwdB A 1 δ x g)) 1 δ x g (0, j) ≠ 0 := by
  dsimp only
  refine lora_start_sgd_step_progress _ _ 1 (1 / 10) 0 _ _ _ 0 0
    (by norm_num) (by norm_num) (by norm_num) ?_
  have h0 : ∀ a b : ℝ, (if (0 : Fin 2).val = 0 then a else b) = a := fun _ _ => rfl
  have h1 : ∀ a b : ℝ, (if (1 : Fin 2).val = 0 then a else b) = b := fun _ _ => rfl
  simp only [Fin.sum_univ_two, h0, h1]
  norm_num

/-- Old broken adapters (`lora/qlora.rs`, `lora/dora.rs`, `transformer/attention.rs`): SGD with
    weight decay fed a zero gradient keeps `B = 0` for every step count `n`. -/
theorem sgd_decay_zero_grad_keeps_zero {ι : Type*} (lr wd : ℝ)
    (grads : ℕ → ι → ℝ) (hzero : ∀ t, grads t = 0) (n : ℕ) :
    sgdDecayIter lr wd grads n 0 = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    funext i
    simp [sgdDecayIter, sgdDecayStep, ih, hzero k]

example :
    sgdDecayIter (1 / 10) (1 / 100) (fun _ : ℕ => (0 : Fin 1 × Fin 1 → ℝ)) 5 0 = 0 :=
  sgd_decay_zero_grad_keeps_zero (1 / 10) (1 / 100) _ (fun _ => rfl) 5

/-- Consequence of `sgd_decay_zero_grad_keeps_zero` (`lora/layer/core.rs`, `lora/qlora.rs`):
    under a zero gradient, the output remains `W x` for every step `n`. -/
theorem lora_zero_grad_output_stuck {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (s : ℝ) (δ x : Fin d_in → ℝ) (lr wd : ℝ)
    (grads : ℕ → Fin d_out × Fin r → ℝ) (hzero : ∀ t, grads t = 0) (n : ℕ) :
    loraForward W A (sgdDecayIter lr wd grads n 0) s δ x =
      fun i => ∑ j : Fin d_in, W (i, j) * x j := by
  rw [sgd_decay_zero_grad_keeps_zero lr wd grads hzero n]
  exact lora_start_output W A 0 s δ x rfl

example :
    loraForward (fun _ : Fin 1 × Fin 1 => (2 : ℝ)) (fun _ : Fin 1 × Fin 1 => (1 : ℝ))
      (sgdDecayIter (1 / 10) (1 / 100) (fun _ : ℕ => (0 : Fin 1 × Fin 1 → ℝ)) 10 0)
      1 (fun _ => 1) (fun _ => 3) =
      fun i => ∑ j : Fin 1, (fun _ : Fin 1 × Fin 1 => (2 : ℝ)) (i, j) * (fun _ => 3) j :=
  lora_zero_grad_output_stuck _ _ 1 _ _ (1 / 10) (1 / 100) _ (fun _ => rfl) 10

/-- General refutation (`lora/qlora.rs`, `lora/layer/core.rs`, `transformer/attention.rs`):
    for all sizes, if `s ≠ 0` and `(A (δ ⊙ x))_k ≠ 0`, the zero backward for `B` is not
    `RightBackward`. (If `s = 0` or `A (δ ⊙ x) = 0`, the `B` branch is zero so the zero backward
    coincides with the true derivative.) -/
theorem lora_zero_backward_B_not_right_of_ne {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (δ x : Fin d_in → ℝ)
    (i : Fin d_out) (k : Fin r)
    (hs : s ≠ 0) (hAx : (∑ j : Fin d_in, A (k, j) * (δ j * x j)) ≠ 0) :
    ¬ RightBackward (fun B' => loraForward W A B' s δ x) (fun _ _ => 0) B := by
  refine not_rightBackward_of_ne (lora_backward_B W A B s δ x)
    (fun i' => if i' = i then 1 else 0) (i, k) ?_
  simp only [loraBwdB, ite_true, mul_one]
  exact mul_ne_zero hs hAx

example :
    ¬ RightBackward
        (fun B' : Fin 1 × Fin 1 → ℝ =>
          loraForward (0 : Fin 1 × Fin 1 → ℝ) unitMat1 B' 1 unitVec1 unitVec1)
        (fun _ _ => 0) (0 : Fin 1 × Fin 1 → ℝ) :=
  lora_zero_backward_B_not_right_of_ne _ _ _ 1 _ _ 0 0 (by norm_num) (by
    simp only [unitMat1, unitVec1, Fin.sum_univ_one]; norm_num)

/-- Old code refutation (`lora/qlora.rs`, `lora/layer/core.rs`, `transformer/attention.rs`):
    the zero backward for `B` is not `RightBackward` on concrete numbers. -/
theorem lora_zero_backward_B_not_right :
    ¬ RightBackward
        (fun B' : Fin 1 × Fin 1 → ℝ =>
          loraForward (0 : Fin 1 × Fin 1 → ℝ) unitMat1 B' 1 unitVec1 unitVec1)
        (fun _ _ => 0) (0 : Fin 1 × Fin 1 → ℝ) :=
  lora_zero_backward_B_not_right_of_ne _ _ _ 1 _ _ 0 0 (by norm_num) (by
    simp only [unitMat1, unitVec1, Fin.sum_univ_one]; norm_num)

end StartAndSGD

/-! ## 6. Target-Module Mapping (`transformer/model.rs`, `trainer.rs`) -/

section Mapping

/-- The seven transformer-block projections (`LoraModule` in
    `finetune/instruct_pipeline/lora_targets.rs`, `trainer.rs`, `transformer/model.rs`). -/
inductive LoraProj
  | qProj | kProj | vProj | oProj | gateProj | upProj | downProj
  deriving DecidableEq, Repr

/-- Canonical emission order `[q, k, v, o, gate, up, down]` (`TransformerTrainer::build`,
    `train/transformer_trainer/trainer.rs`). -/
def canonicalProjs : List LoraProj :=
  [.qProj, .kProj, .vProj, .oProj, .gateProj, .upProj, .downProj]

/-- Tagged per-layer adapter list (`TransformerTrainer::build`, `trainer.rs`). -/
def buildTaggedAdapters {α : Type*} (mk : LoraProj → α) (targets : List LoraProj) :
    List (LoraProj × α) :=
  (canonicalProjs.filter (fun p => decide (p ∈ targets))).map (fun p => (p, mk p))

/-- Tag dispatch (`find` in `Transformer::forward_hidden_with_lora`, `transformer/model.rs`). -/
def dispatchByTag {α : Type*} (adapters : List (LoraProj × α)) (m : LoraProj) : Option α :=
  (adapters.find? (fun e => decide (e.1 = m))).map Prod.snd

private lemma mem_canonicalProjs (m : LoraProj) : m ∈ canonicalProjs := by
  cases m <;> decide

private lemma find_map_pair {α : Type*} (mk : LoraProj → α)
    (l : List LoraProj) (m : LoraProj) :
    (l.map (fun p => (p, mk p))).find? (fun e => decide (e.1 = m)) =
      if m ∈ l then some (m, mk m) else none := by
  induction l with
  | nil => simp
  | cons a t ih =>
    by_cases ham : a = m
    · subst ham; simp
    · have hma : m ≠ a := Ne.symm ham
      simp only [List.map_cons, List.find?_cons, decide_eq_false ham, ih, List.mem_cons,
        hma, false_or]

/-- `TransformerTrainer::build` (`trainer.rs`) + `Transformer::forward_hidden_with_lora`
    (`transformer/model.rs`): for every target list, tag dispatch gives `m` its adapter iff
    `m ∈ targets`. -/
theorem dispatchByTag_buildTaggedAdapters {α : Type*} (mk : LoraProj → α)
    (targets : List LoraProj) (m : LoraProj) :
    dispatchByTag (buildTaggedAdapters mk targets) m =
      if m ∈ targets then some (mk m) else none := by
  unfold dispatchByTag buildTaggedAdapters
  rw [find_map_pair]
  have hmem : m ∈ canonicalProjs.filter (fun p => decide (p ∈ targets)) ↔ m ∈ targets := by
    simp [mem_canonicalProjs]
  by_cases hm : m ∈ targets
  · rw [if_pos (hmem.mpr hm), if_pos hm]; rfl
  · rw [if_neg (mt hmem.mp hm), if_neg hm]; rfl

/-- Projection output given base `W` and optional adapter (`forward_hidden_with_lora`,
    `transformer/model.rs`). -/
def applyProjAdapter {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ)
    (ad : Option ((Fin r × Fin d_in → ℝ) × (Fin d_out × Fin r → ℝ) × ℝ))
    (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  match ad with
  | none => fun i => ∑ j : Fin d_in, W (i, j) * x j
  | some (A, B, s) => loraForward W A B s (fun _ => 1) x

/-- Consequence (`transformer/model.rs`, `trainer.rs`): any non-target projection keeps `W x`. -/
theorem non_target_keeps_base_output {d_out d_in r : ℕ}
    (mk : LoraProj → (Fin r × Fin d_in → ℝ) × (Fin d_out × Fin r → ℝ) × ℝ)
    (targets : List LoraProj) (m : LoraProj) (hm : m ∉ targets)
    (W : Fin d_out × Fin d_in → ℝ) (x : Fin d_in → ℝ) :
    applyProjAdapter W (dispatchByTag (buildTaggedAdapters mk targets) m) x =
      fun i => ∑ j : Fin d_in, W (i, j) * x j := by
  rw [dispatchByTag_buildTaggedAdapters, if_neg hm]; rfl

example :
    let mk : LoraProj → (Fin 1 × Fin 1 → ℝ) × (Fin 1 × Fin 1 → ℝ) × ℝ :=
      fun _ => (fun _ => 1, fun _ => 5, 1)
    applyProjAdapter (fun _ : Fin 1 × Fin 1 => (2 : ℝ))
      (dispatchByTag (buildTaggedAdapters mk [.qProj]) .vProj) (fun _ => 3) =
      fun i => ∑ j : Fin 1, (fun _ : Fin 1 × Fin 1 => (2 : ℝ)) (i, j) * (fun _ => 3) j :=
  non_target_keeps_base_output _ [.qProj] .vProj (by decide) _ _

/-- Special case (`transformer/model.rs`, `trainer.rs`): targeting `[qProj]` leaves every other
    projection at `W x`. -/
theorem q_only_changes_only_q {d_out d_in r : ℕ}
    (mk : LoraProj → (Fin r × Fin d_in → ℝ) × (Fin d_out × Fin r → ℝ) × ℝ)
    (m : LoraProj) (hm : m ≠ .qProj)
    (W : Fin d_out × Fin d_in → ℝ) (x : Fin d_in → ℝ) :
    applyProjAdapter W (dispatchByTag (buildTaggedAdapters mk [.qProj]) m) x =
      fun i => ∑ j : Fin d_in, W (i, j) * x j :=
  non_target_keeps_base_output mk [.qProj] m (by simpa using hm) W x

example :
    let mk : LoraProj → (Fin 1 × Fin 1 → ℝ) × (Fin 1 × Fin 1 → ℝ) × ℝ :=
      fun _ => (fun _ => 1, fun _ => 5, 1)
    applyProjAdapter (fun _ : Fin 1 × Fin 1 => (2 : ℝ))
      (dispatchByTag (buildTaggedAdapters mk [.qProj]) .kProj) (fun _ => 3) =
      fun i => ∑ j : Fin 1, (fun _ : Fin 1 × Fin 1 => (2 : ℝ)) (i, j) * (fun _ => 3) j :=
  q_only_changes_only_q _ .kProj (by decide) _ _

/-- Untagged adapter list built by old `TransformerTrainer::build` (`trainer.rs`). -/
def buildUntaggedAdapters {α : Type*} (mk : LoraProj → α) (targets : List LoraProj) : List α :=
  (canonicalProjs.filter (fun p => decide (p ∈ targets))).map mk

/-- Old untagged count dispatch (`Transformer::forward_hidden_with_lora`, `transformer/model.rs`):
    `1 -> [q]`, `2 -> [q, v]`, `4 -> [q, k, v, o]`, `7 -> all`. -/
def dispatchByCount {α : Type*} (s : List α) (m : LoraProj) : Option α :=
  match s with
  | [a0] => match m with | .qProj => some a0 | _ => none
  | [a0, a1] => match m with | .qProj => some a0 | .vProj => some a1 | _ => none
  | [a0, a1, a2, a3] =>
    match m with
    | .qProj => some a0 | .kProj => some a1 | .vProj => some a2 | .oProj => some a3
    | _ => none
  | [a0, a1, a2, a3, a4, a5, a6] =>
    match m with
    | .qProj => some a0 | .kProj => some a1 | .vProj => some a2 | .oProj => some a3
    | .gateProj => some a4 | .upProj => some a5 | .downProj => some a6
  | _ => none

/-- Concrete per-projection adapters for refuting the old count-based dispatch
    (`transformer/model.rs`, `trainer.rs`). -/
def sampleAdapters :
    LoraProj → (Fin 1 × Fin 1 → ℝ) × (Fin 1 × Fin 1 → ℝ) × ℝ
  | .qProj => (fun _ => 1, fun _ => 2, 1)
  | .kProj => (fun _ => 1, fun _ => 5, 1)
  | .vProj => (fun _ => 1, fun _ => 7, 1)
  | _ => (fun _ => 0, fun _ => 0, 1)

/-- Old count rule (`transformer/model.rs`, `trainer.rs`) on `[vProj]`: puts `v`'s adapter on
    `qProj` (`8` vs base `1`) and leaves `vProj` unadapted (`1` vs `8`). -/
theorem count_rule_wrong_for_v :
    applyProjAdapter unitMat1
        (dispatchByCount (buildUntaggedAdapters sampleAdapters [.vProj]) .qProj)
        unitVec1 0 = 8 ∧
      applyProjAdapter unitMat1
        (dispatchByTag (buildTaggedAdapters sampleAdapters [.vProj]) .qProj)
        unitVec1 0 = 1 ∧
      applyProjAdapter unitMat1
        (dispatchByCount (buildUntaggedAdapters sampleAdapters [.vProj]) .vProj)
        unitVec1 0 = 1 ∧
      applyProjAdapter unitMat1
        (dispatchByTag (buildTaggedAdapters sampleAdapters [.vProj]) .vProj)
        unitVec1 0 = 8 ∧
      applyProjAdapter unitMat1
          (dispatchByCount (buildUntaggedAdapters sampleAdapters [.vProj]) .qProj)
          unitVec1 0 ≠
        applyProjAdapter unitMat1
          (dispatchByTag (buildTaggedAdapters sampleAdapters [.vProj]) .qProj)
          unitVec1 0 ∧
      applyProjAdapter unitMat1
          (dispatchByCount (buildUntaggedAdapters sampleAdapters [.vProj]) .vProj)
          unitVec1 0 ≠
        applyProjAdapter unitMat1
          (dispatchByTag (buildTaggedAdapters sampleAdapters [.vProj]) .vProj)
          unitVec1 0 := by
  have hfilt :
      canonicalProjs.filter (fun p => decide (p ∈ [LoraProj.vProj])) = [.vProj] := by decide
  have hold : buildUntaggedAdapters sampleAdapters [.vProj] = [sampleAdapters .vProj] := by
    rw [buildUntaggedAdapters, hfilt]; rfl
  have h1 : applyProjAdapter unitMat1
      (dispatchByCount (buildUntaggedAdapters sampleAdapters [.vProj]) .qProj)
      unitVec1 0 = 8 := by
    rw [hold]
    simp only [unitMat1, unitVec1, dispatchByCount, applyProjAdapter, sampleAdapters, loraForward,
      Fin.sum_univ_one]
    norm_num
  have h2 : applyProjAdapter unitMat1
      (dispatchByTag (buildTaggedAdapters sampleAdapters [.vProj]) .qProj)
      unitVec1 0 = 1 := by
    rw [dispatchByTag_buildTaggedAdapters, if_neg (by decide : LoraProj.qProj ∉ [.vProj])]
    simp only [unitMat1, unitVec1, applyProjAdapter, Fin.sum_univ_one]; norm_num
  have h3 : applyProjAdapter unitMat1
      (dispatchByCount (buildUntaggedAdapters sampleAdapters [.vProj]) .vProj)
      unitVec1 0 = 1 := by
    rw [hold]
    simp only [unitMat1, unitVec1, dispatchByCount, applyProjAdapter, Fin.sum_univ_one]; norm_num
  have h4 : applyProjAdapter unitMat1
      (dispatchByTag (buildTaggedAdapters sampleAdapters [.vProj]) .vProj)
      unitVec1 0 = 8 := by
    rw [dispatchByTag_buildTaggedAdapters, if_pos (by decide : LoraProj.vProj ∈ [.vProj])]
    simp only [unitMat1, unitVec1, applyProjAdapter, sampleAdapters, loraForward, Fin.sum_univ_one]
    norm_num
  refine ⟨h1, h2, h3, h4, ?_, ?_⟩
  · rw [h1, h2]; norm_num
  · rw [h3, h4]; norm_num

/-- Old count rule (`transformer/model.rs`, `trainer.rs`) on `[qProj, kProj]`: leaves `kProj`
    unadapted (`1` vs `6`) and puts `k`'s adapter on `vProj` (`6` vs base `1`). -/
theorem count_rule_wrong_for_qk :
    applyProjAdapter unitMat1
        (dispatchByCount (buildUntaggedAdapters sampleAdapters [.qProj, .kProj]) .kProj)
        unitVec1 0 = 1 ∧
      applyProjAdapter unitMat1
        (dispatchByTag (buildTaggedAdapters sampleAdapters [.qProj, .kProj]) .kProj)
        unitVec1 0 = 6 ∧
      applyProjAdapter unitMat1
        (dispatchByCount (buildUntaggedAdapters sampleAdapters [.qProj, .kProj]) .vProj)
        unitVec1 0 = 6 ∧
      applyProjAdapter unitMat1
        (dispatchByTag (buildTaggedAdapters sampleAdapters [.qProj, .kProj]) .vProj)
        unitVec1 0 = 1 ∧
      applyProjAdapter unitMat1
          (dispatchByCount (buildUntaggedAdapters sampleAdapters [.qProj, .kProj]) .kProj)
          unitVec1 0 ≠
        applyProjAdapter unitMat1
          (dispatchByTag (buildTaggedAdapters sampleAdapters [.qProj, .kProj]) .kProj)
          unitVec1 0 ∧
      applyProjAdapter unitMat1
          (dispatchByCount (buildUntaggedAdapters sampleAdapters [.qProj, .kProj]) .vProj)
          unitVec1 0 ≠
        applyProjAdapter unitMat1
          (dispatchByTag (buildTaggedAdapters sampleAdapters [.qProj, .kProj]) .vProj)
          unitVec1 0 := by
  have hfilt :
      canonicalProjs.filter (fun p => decide (p ∈ [LoraProj.qProj, LoraProj.kProj])) =
        [.qProj, .kProj] := by decide
  have hold :
      buildUntaggedAdapters sampleAdapters [.qProj, .kProj] =
        [sampleAdapters .qProj, sampleAdapters .kProj] := by
    rw [buildUntaggedAdapters, hfilt]; rfl
  have h1 : applyProjAdapter unitMat1
      (dispatchByCount (buildUntaggedAdapters sampleAdapters [.qProj, .kProj]) .kProj)
      unitVec1 0 = 1 := by
    rw [hold]
    simp only [unitMat1, unitVec1, dispatchByCount, applyProjAdapter, Fin.sum_univ_one]; norm_num
  have h2 : applyProjAdapter unitMat1
      (dispatchByTag (buildTaggedAdapters sampleAdapters [.qProj, .kProj]) .kProj)
      unitVec1 0 = 6 := by
    rw [dispatchByTag_buildTaggedAdapters,
      if_pos (by decide : LoraProj.kProj ∈ [.qProj, .kProj])]
    simp only [unitMat1, unitVec1, applyProjAdapter, sampleAdapters, loraForward, Fin.sum_univ_one]
    norm_num
  have h3 : applyProjAdapter unitMat1
      (dispatchByCount (buildUntaggedAdapters sampleAdapters [.qProj, .kProj]) .vProj)
      unitVec1 0 = 6 := by
    rw [hold]
    simp only [unitMat1, unitVec1, dispatchByCount, applyProjAdapter, sampleAdapters, loraForward,
      Fin.sum_univ_one]
    norm_num
  have h4 : applyProjAdapter unitMat1
      (dispatchByTag (buildTaggedAdapters sampleAdapters [.qProj, .kProj]) .vProj)
      unitVec1 0 = 1 := by
    rw [dispatchByTag_buildTaggedAdapters,
      if_neg (by decide : LoraProj.vProj ∉ [.qProj, .kProj])]
    simp only [unitMat1, unitVec1, applyProjAdapter, Fin.sum_univ_one]; norm_num
  refine ⟨h1, h2, h3, h4, ?_, ?_⟩
  · rw [h1, h2]; norm_num
  · rw [h3, h4]; norm_num

end Mapping

end ProvableContracts.Autograd
