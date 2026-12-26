import Mathlib.Data.Matrix.Mul
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# Hybrid Layer Dispatch and Linear Attention Invariants

Proves the algebraic and structural obligations of `contracts/hybrid-layer-dispatch-v1.yaml`:
layer dispatch partition, matrix associativity, linear vs softmax distinction,
asymmetric K/V shapes and O-projection residual preservation, exact head grouping,
and causal 1D convolution length preservation and window support.
-/

namespace ProvableContracts.Theorems.Inference.HybridLayerDispatch

open Matrix
open scoped BigOperators

/-- Layer kind for hybrid attention / linear-attention architectures. -/
inductive LayerKind where | attention | linear deriving DecidableEq, Repr

/-- Pure layer-index dispatch into the architecture's layer schedule. -/
def dispatch (layerTypes : List LayerKind) (i : Fin layerTypes.length) : LayerKind := layerTypes[i]

/-- HL-INV-001: Every valid layer index dispatches exclusively to `attention` or `linear`. -/
theorem hybrid_dispatch_partition (layerTypes : List LayerKind) (i : Fin layerTypes.length) :
    (dispatch layerTypes i = LayerKind.attention ∨ dispatch layerTypes i = LayerKind.linear) ∧
    ¬(dispatch layerTypes i = LayerKind.attention ∧ dispatch layerTypes i = LayerKind.linear) := by
  cases h : dispatch layerTypes i <;> simp

/-- Attention and linear layer counts partition the total layer count `L`. -/
lemma hybrid_dispatch_count (layerTypes : List LayerKind) :
    (layerTypes.filter (· == LayerKind.attention)).length +
    (layerTypes.filter (· == LayerKind.linear)).length = layerTypes.length := by
  induction layerTypes with
  | nil => rfl
  | cons k ks ih => cases k <;> simp <;> omega

/-- Linear attention associativity: `(V * Kᵀ) * Q = V * (Kᵀ * Q)` over `ℝ`. -/
lemma linear_associativity {m n d p : ℕ}
    (V : Matrix (Fin m) (Fin n) ℝ) (K : Matrix (Fin d) (Fin n) ℝ)
    (Q : Matrix (Fin d) (Fin p) ℝ) :
    (V * Kᵀ) * Q = V * (Kᵀ * Q) :=
  Matrix.mul_assoc V Kᵀ Q

/-- HL-INV-002: General matrix multiplication associativity over `ℝ` (exact, zero tolerance). -/
theorem matmul_assoc {m n k p : ℕ}
    (A : Matrix (Fin m) (Fin n) ℝ) (B : Matrix (Fin n) (Fin k) ℝ)
    (C : Matrix (Fin k) (Fin p) ℝ) :
    (A * B) * C = A * (B * C) :=
  Matrix.mul_assoc A B C

/-- Unnormalized linear attention `(Q * Kᵀ) * V`. -/
def linearAttn {n dk dv : ℕ} (Q K : Matrix (Fin n) (Fin dk) ℝ)
    (V : Matrix (Fin n) (Fin dv) ℝ) : Matrix (Fin n) (Fin dv) ℝ := (Q * Kᵀ) * V

/-- Row-wise softmax over `Fin n`. -/
noncomputable def softmaxRow {n : ℕ} (row : Fin n → ℝ) (j : Fin n) : ℝ :=
  Real.exp (row j) / ∑ l : Fin n, Real.exp (row l)

/-- Softmax attention `softmax(Q * Kᵀ) * V`. -/
noncomputable def softmaxAttn {n dk dv : ℕ} (Q K : Matrix (Fin n) (Fin dk) ℝ)
    (V : Matrix (Fin n) (Fin dv) ℝ) : Matrix (Fin n) (Fin dv) ℝ :=
  Matrix.of (fun i j => softmaxRow ((Q * Kᵀ) i) j) * V

/-- Concrete 1×1 witness proving linear attention differs from softmax attention. -/
theorem linear_no_softmax :
    ∃ (Q K V : Matrix (Fin 1) (Fin 1) ℝ), linearAttn Q K V ≠ softmaxAttn Q K V := by
  refine ⟨0, 0, Matrix.of (fun _ _ => (1 : ℝ)), ?_⟩
  intro h
  have h00 := congrArg (fun M => M 0 0) h
  simp [linearAttn, softmaxAttn, softmaxRow, Matrix.mul_apply, Real.exp_zero] at h00

/-- Dimension configuration for linear attention layers with asymmetric K/V heads. -/
structure LinearDims where
  nK : ℕ
  dK : ℕ
  nV : ℕ
  dV : ℕ
  hiddenDim : ℕ

def LinearDims.kDim (c : LinearDims) : ℕ := c.nK * c.dK
def LinearDims.vDim (c : LinearDims) : ℕ := c.nV * c.dV

/-- Dot product, output projection `W_o @ v`, and residual addition `x + delta`. -/
def dotList (a b : List ℝ) : ℝ := (a.zipWith (· * ·) b).sum
def oProj (W_o : List (List ℝ)) (v : List ℝ) : List ℝ := W_o.map (fun row => dotList row v)
def residualAdd (x delta : List ℝ) : List ℝ := x.zipWith (· + ·) delta

/-- Asymmetric K/V head counts and dimensions are realizable with `K_dim = n_k * d_k`, `V_dim = n_v * d_v`. -/
theorem linear_shapes_asymmetric :
    ∃ c : LinearDims, c.nK ≠ c.nV ∧ c.dK ≠ c.dV ∧
      c.kDim = c.nK * c.dK ∧ c.vDim = c.nV * c.dV :=
  ⟨⟨2, 64, 4, 128, 512⟩, by decide, by decide, rfl, rfl⟩

/-- HL-INV-004: `oProj` output dimension equals `hiddenDim` iff `W_o.length = hiddenDim`, preserved by residual add. -/
theorem residual_shape_preservation (W_o : List (List ℝ)) (v x : List ℝ) (hiddenDim : ℕ) :
    ((oProj W_o v).length = hiddenDim ↔ W_o.length = hiddenDim) ∧
    (x.length = hiddenDim → W_o.length = hiddenDim → (residualAdd x (oProj W_o v)).length = hiddenDim) := by
  refine ⟨by simp [oProj], fun hx hW => ?_⟩
  simp [residualAdd, oProj, hx, hW]

/-- HL-INV-003: `n_v % n_k = 0` iff `n_v` is a positive integer multiple of `n_k` (for `0 < n_k ≤ n_v`). -/
theorem head_grouping_exact (nK nV : ℕ) (hK : 0 < nK) (hle : nK ≤ nV) :
    nV % nK = 0 ↔ ∃ g : ℕ, 0 < g ∧ nV = nK * g := by
  constructor
  · intro hmod
    exact ⟨nV / nK, Nat.div_pos hle hK, (Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hmod)).symm⟩
  · rintro ⟨g, _, rfl⟩
    exact Nat.mul_mod_right nK g

/-- Single-position causal 1D convolution tap sum with implicit left padding `w.length - 1`. -/
def causalConvAt (x w : List ℝ) (t : ℕ) : ℝ :=
  ((List.range w.length).map fun m =>
    w.getD m 0 * (if m ≤ t then x.getD (t - m) 0 else 0)).sum

/-- Causal 1D convolution over sequence `x` with kernel `w` (padding `k - 1`). -/
def causalConv1d (x w : List ℝ) : List ℝ :=
  (List.range x.length).map (causalConvAt x w)

/-- HL-INV-005: Causal Conv1D preserves sequence length identically. -/
theorem conv1d_causal_length (x w : List ℝ) :
    (causalConv1d x w).length = x.length := by
  simp [causalConv1d]

/-- Output at `t` depends solely on `x[i]` for `t - k + 1 ≤ i ≤ t` (zero dependence on `j > t` or `j < t - k + 1`). -/
lemma conv1d_causal_support (x₁ x₂ w : List ℝ) (t : ℕ)
    (ht₁ : t < x₁.length) (ht₂ : t < x₂.length)
    (hwin : ∀ i : ℕ, t < i + w.length → i ≤ t → x₁.getD i 0 = x₂.getD i 0) :
    (causalConv1d x₁ w).getD t 0 = (causalConv1d x₂ w).getD t 0 := by
  simp only [causalConv1d, List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_range ht₁, List.getElem?_range ht₂, Option.map_some, Option.getD_some]
  unfold causalConvAt
  congr 1
  refine List.map_congr_left fun m hm => ?_
  rw [List.mem_range] at hm
  split_ifs with hmt
  · rw [hwin (t - m) (by omega) (by omega)]
  · rfl

/-- HL-EQ-006: Lane-blocked SIMD linear attention (`B` blocks × `W` lanes) equals scalar `linearAttn` exactly. -/
theorem hybrid_layer_simd_linear_attn_equiv {B W dk dv : ℕ}
    (Q K : Matrix (Fin (B * W)) (Fin dk) ℝ) (V : Matrix (Fin (B * W)) (Fin dv) ℝ) (i : Fin (B * W)) (j : Fin dv) :
    ∑ k : Fin dk, Q i k * ∑ b : Fin B, ∑ w : Fin W, K (finProdFinEquiv (b, w)) k * V (finProdFinEquiv (b, w)) j =
    linearAttn Q K V i j := by
  rw [linearAttn, Matrix.mul_assoc]; simp only [Matrix.mul_apply, Matrix.transpose_apply]
  refine Finset.sum_congr rfl fun k _ => congrArg (Q i k * ·) ?_
  rw [← Fintype.sum_prod_type']; exact Fintype.sum_equiv finProdFinEquiv _ _ (fun _ => rfl)

end ProvableContracts.Theorems.Inference.HybridLayerDispatch
