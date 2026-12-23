import ProvableContracts.Theorems.Autograd.Compose
import ProvableContracts.Theorems.Autograd.Linear

/-!
# Matrix Multiplication, Transpose, and Broadcast Add Backward Steps

Proves `RightBackward` for the linear algebra primitives used inside GCN layers:
`autograd/ops/activation.rs` (`Tensor::matmul`, `Tensor::transpose`, `Tensor::broadcast_add`)
and `autograd/gradient.rs` (`MatmulBackward`, `TransposeBackward`, `BroadcastAddBackward`).
-/

namespace ProvableContracts.Autograd

/-- `autograd/ops/activation.rs` `Tensor::matmul`:
`(A B) (i, j) = ∑ k, A (i, k) * B (k, j)`. -/
def matmul2D {N K M : Type*} [Fintype K]
    (A : N × K → ℝ) (B : K × M → ℝ) (p : N × M) : ℝ :=
  ∑ k : K, A (p.1, k) * B (k, p.2)

/-- `autograd/gradient.rs` `MatmulBackward` left gradient `g @ Bᵀ`. -/
def matmul2DBwdL {N K M : Type*} [Fintype M]
    (B : K × M → ℝ) (g : N × M → ℝ) (p : N × K) : ℝ :=
  ∑ j : M, g (p.1, j) * B (p.2, j)

/-- `autograd/gradient.rs` `MatmulBackward` right gradient `Aᵀ @ g`. -/
def matmul2DBwdR {N K M : Type*} [Fintype N]
    (A : N × K → ℝ) (g : N × M → ℝ) (p : K × M) : ℝ :=
  ∑ i : N, A (i, p.1) * g (i, p.2)

/-- `autograd/ops/activation.rs` `Tensor::transpose` / `autograd/gradient.rs`
`TransposeBackward`: 2D transpose `(Wᵀ) (k, j) = W (j, k)`. -/
def transpose2D {M K : Type*} (W : M × K → ℝ) (p : K × M) : ℝ :=
  W (p.2, p.1)

/-- `autograd/ops/activation.rs` `Tensor::broadcast_add`: adds bias `b` to every row of `H`. -/
def broadcastAdd {N M : Type*} (H : N × M → ℝ) (b : M → ℝ) (p : N × M) : ℝ :=
  H p + b p.2

/-- `autograd/gradient.rs` `BroadcastAddBackward` bias gradient: sums `g` over all rows `N`. -/
def broadcastAddBwdR {N M : Type*} [Fintype N] (g : N × M → ℝ) (j : M) : ℝ :=
  ∑ i : N, g (i, j)

/-- `autograd/gradient.rs` `MatmulBackward` (left factor): with `B` fixed, `matmul2DBwdL B`
is the right backward step of `A ↦ matmul2D A B` at every `A` (`B` fixed; no hypotheses). -/
theorem matmul2D_rightBackward_left {N K M : Type*} [Fintype N] [Fintype K] [Fintype M]
    (A : N × K → ℝ) (B : K × M → ℝ) :
    RightBackward (fun Y => matmul2D Y B) (matmul2DBwdL B) A :=
  rightBackward_of_eq fun g Y => by
    rw [asMap_apply, Fintype.sum_prod_type, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun i _ => ?_
    calc ∑ j : M, g (i, j) * matmul2D Y B (i, j)
        = ∑ j : M, ∑ k : K, g (i, j) * B (k, j) * Y (i, k) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          unfold matmul2D; rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [← mul_assoc, mul_right_comm (g (i, j)) (Y (i, k)) (B (k, j))]
      _ = ∑ k : K, ∑ j : M, g (i, j) * B (k, j) * Y (i, k) := Finset.sum_comm
      _ = ∑ k : K, matmul2DBwdL B g (i, k) * Y (i, k) :=
          Finset.sum_congr rfl fun _ _ => by unfold matmul2DBwdL; rw [Finset.sum_mul]

/-- `autograd/gradient.rs` `MatmulBackward` (right factor): with `A` fixed, `matmul2DBwdR A`
is the right backward step of `B ↦ matmul2D A B` at every `B` (`A` fixed; no hypotheses). -/
theorem matmul2D_rightBackward_right {N K M : Type*} [Fintype N] [Fintype K] [Fintype M]
    (A : N × K → ℝ) (B : K × M → ℝ) :
    RightBackward (fun Y => matmul2D A Y) (matmul2DBwdR A) B :=
  rightBackward_of_eq fun g Y => by
    rw [asMap_apply, Fintype.sum_prod_type, Fintype.sum_prod_type]
    calc ∑ i : N, ∑ j : M, g (i, j) * matmul2D A Y (i, j)
        = ∑ i : N, ∑ j : M, ∑ k : K, A (i, k) * g (i, j) * Y (k, j) := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          unfold matmul2D; rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [← mul_assoc, mul_comm (g (i, j)) (A (i, k))]
      _ = ∑ i : N, ∑ k : K, ∑ j : M, A (i, k) * g (i, j) * Y (k, j) :=
          Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = ∑ k : K, ∑ i : N, ∑ j : M, A (i, k) * g (i, j) * Y (k, j) := Finset.sum_comm
      _ = ∑ k : K, ∑ j : M, matmul2DBwdR A g (k, j) * Y (k, j) := by
          refine Finset.sum_congr rfl fun _ _ => ?_
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun _ _ => by unfold matmul2DBwdR; rw [Finset.sum_mul]

/-- `autograd/gradient.rs` `TransposeBackward`: `transpose2D` is its own right backward step
at every `W` (no hypotheses). -/
theorem transpose2D_rightBackward {M K : Type*} [Fintype M] [Fintype K] (W : M × K → ℝ) :
    RightBackward transpose2D transpose2D W :=
  rightBackward_of_eq fun g Y => by
    rw [asMap_apply, Fintype.sum_prod_type, Fintype.sum_prod_type, Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => rfl

/-- `autograd/gradient.rs` `BroadcastAddBackward` (left operand): with `b` fixed, the identity
is the right backward step of `H ↦ broadcastAdd H b` (`b` fixed; no hypotheses). -/
theorem broadcastAdd_rightBackward_left {N M : Type*} [Fintype N] [Fintype M]
    (H : N × M → ℝ) (b : M → ℝ) :
    RightBackward (fun Y => broadcastAdd Y b) (fun g => g) H := fun g => by
  convert (asMap g).hasFDerivAt.add_const (∑ p : N × M, g p * b p.2) using 1
  funext Y; simp only [broadcastAdd, asMap_apply, mul_add, Finset.sum_add_distrib]

/-- `autograd/gradient.rs` `BroadcastAddBackward` (bias operand): with `H` fixed,
`broadcastAddBwdR` (row sum) is the right backward step of `b ↦ broadcastAdd H b`
(`H` fixed; no hypotheses). -/
theorem broadcastAdd_rightBackward_right {N M : Type*} [Fintype N] [Fintype M]
    (H : N × M → ℝ) (b : M → ℝ) :
    RightBackward (fun c => broadcastAdd H c) (broadcastAddBwdR (N := N)) b := fun g => by
  convert (asMap (broadcastAddBwdR (N := N) g)).hasFDerivAt.const_add
    (∑ p : N × M, g p * H p) using 1
  funext c; simp only [broadcastAdd, mul_add, Finset.sum_add_distrib]
  congr 1; rw [asMap_apply, Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_congr rfl fun _ _ => ?_
  unfold broadcastAddBwdR; rw [Finset.sum_mul]

end ProvableContracts.Autograd
