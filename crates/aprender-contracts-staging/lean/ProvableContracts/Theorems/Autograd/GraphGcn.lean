import ProvableContracts.Theorems.Autograd.GraphMatmul
import ProvableContracts.Theorems.Autograd.GraphNorm

/-!
# Whole GCN Layer Backward Steps (`nn/gnn/mod.rs` and `gnn/mod.rs`)

Composes matmul, transpose, propagation, and broadcast bias addition via `rightBackward_comp`:
- `nn/gnn/mod.rs` `GCNConv::forward` (`h = x W`, then `propagate`, then bias): right backward
  steps for `x` (`W`, `b` fixed), for `W` (`x`, `b` fixed), and for `b` (`x`, `W` fixed).
- `gnn/mod.rs` `GCNConv::forward_gnn` (`propagate` with `gcn_edges`, then `nn/linear.rs`
  `Linear::forward` `h Wᵀ + b`): right backward steps for `x`, `W`, and `b`.
Neither layer applies an activation.
-/

namespace ProvableContracts.Autograd

/-- `nn/gnn/mod.rs` `GCNConv::forward` (with bias; no activation): `h = x W`, then `propagate`
with `nnGcnCoef`, then `broadcast_add` of `b`. -/
noncomputable def nnGcnLayer {N E D₁ D₂ : Type*} [Fintype E] [Fintype D₁] [DecidableEq N]
    (src tgt : E → N) (edgeWeight : E → ℝ) (normalize : Bool)
    (x : N × D₁ → ℝ) (W : D₁ × D₂ → ℝ) (b : D₂ → ℝ) : N × D₂ → ℝ :=
  broadcastAdd (propagate src tgt (nnGcnCoef src tgt edgeWeight normalize) (matmul2D x W)) b

/-- `nn/gnn/mod.rs` `GCNConv::forward` for `x`: `matmul2DBwdL W ∘ propagateBwd` is right at
every `x` (`src`, `tgt`, `edgeWeight`, `normalize`, `W`, `b` fixed; no hypotheses). -/
theorem nnGcnLayer_rightBackward_x {N E D₁ D₂ : Type*}
    [Fintype N] [Fintype E] [Fintype D₁] [Fintype D₂] [DecidableEq N]
    (src tgt : E → N) (edgeWeight : E → ℝ) (normalize : Bool)
    (x : N × D₁ → ℝ) (W : D₁ × D₂ → ℝ) (b : D₂ → ℝ) :
    RightBackward (fun y => nnGcnLayer src tgt edgeWeight normalize y W b)
      (fun g => matmul2DBwdL W (propagateBwd src tgt
        (nnGcnCoef src tgt edgeWeight normalize) g)) x :=
  rightBackward_comp
    (rightBackward_comp (matmul2D_rightBackward_left x W)
      (nnGcn_rightBackward src tgt edgeWeight normalize (matmul2D x W)))
    (broadcastAdd_rightBackward_left _ b)

/-- `nn/gnn/mod.rs` `GCNConv::forward` for `W`: `matmul2DBwdR x ∘ propagateBwd` is right at
every `W` (`src`, `tgt`, `edgeWeight`, `normalize`, `x`, `b` fixed; no hypotheses). -/
theorem nnGcnLayer_rightBackward_W {N E D₁ D₂ : Type*}
    [Fintype N] [Fintype E] [Fintype D₁] [Fintype D₂] [DecidableEq N]
    (src tgt : E → N) (edgeWeight : E → ℝ) (normalize : Bool)
    (x : N × D₁ → ℝ) (W : D₁ × D₂ → ℝ) (b : D₂ → ℝ) :
    RightBackward (fun V => nnGcnLayer src tgt edgeWeight normalize x V b)
      (fun g => matmul2DBwdR x (propagateBwd src tgt
        (nnGcnCoef src tgt edgeWeight normalize) g)) W :=
  rightBackward_comp
    (rightBackward_comp (matmul2D_rightBackward_right x W)
      (nnGcn_rightBackward src tgt edgeWeight normalize (matmul2D x W)))
    (broadcastAdd_rightBackward_left _ b)

/-- `nn/gnn/mod.rs` `GCNConv::forward` for `b`: `broadcastAddBwdR` (row sum) is right at
every `b` (`src`, `tgt`, `edgeWeight`, `normalize`, `x`, `W` fixed; no hypotheses). -/
theorem nnGcnLayer_rightBackward_b {N E D₁ D₂ : Type*}
    [Fintype N] [Fintype E] [Fintype D₁] [Fintype D₂] [DecidableEq N]
    (src tgt : E → N) (edgeWeight : E → ℝ) (normalize : Bool)
    (x : N × D₁ → ℝ) (W : D₁ × D₂ → ℝ) (b : D₂ → ℝ) :
    RightBackward (fun c => nnGcnLayer src tgt edgeWeight normalize x W c)
      (broadcastAddBwdR (N := N)) b :=
  broadcastAdd_rightBackward_right _ b

/-- `gnn/mod.rs` `GCNConv::forward_gnn` (`propagate` with `gcn_edges`, then `nn/linear.rs`
`Linear::forward` `h Wᵀ + b`; no activation). -/
noncomputable def gnnGcnLayer {N E D₁ D₂ : Type*}
    [Fintype N] [Fintype E] [Fintype D₁] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool)
    (x : N × D₁ → ℝ) (W : D₂ × D₁ → ℝ) (b : D₂ → ℝ) : N × D₂ → ℝ :=
  broadcastAdd (matmul2D (propagate (symSrc src tgt) (symTgt src tgt)
    (gnnGcnCoef src tgt selfLoops) x) (transpose2D W)) b

/-- `gnn/mod.rs` `GCNConv::forward_gnn` for `x`: `propagateBwd ∘ matmul2DBwdL (transpose2D W)`
is right at every `x` (`src`, `tgt`, `selfLoops`, `W`, `b` fixed; no hypotheses). -/
theorem gnnGcnLayer_rightBackward_x {N E D₁ D₂ : Type*}
    [Fintype N] [Fintype E] [Fintype D₁] [Fintype D₂] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool)
    (x : N × D₁ → ℝ) (W : D₂ × D₁ → ℝ) (b : D₂ → ℝ) :
    RightBackward (fun y => gnnGcnLayer src tgt selfLoops y W b)
      (fun g => propagateBwd (symSrc src tgt) (symTgt src tgt) (gnnGcnCoef src tgt selfLoops)
        (matmul2DBwdL (transpose2D W) g)) x :=
  rightBackward_comp
    (rightBackward_comp (gnnGcn_rightBackward src tgt selfLoops x)
      (matmul2D_rightBackward_left _ (transpose2D W)))
    (broadcastAdd_rightBackward_left _ b)

/-- `gnn/mod.rs` `GCNConv::forward_gnn` for `W`: `transpose2D ∘ matmul2DBwdR (propagate ... x)`
is right at every `W` (`src`, `tgt`, `selfLoops`, `x`, `b` fixed; no hypotheses). -/
theorem gnnGcnLayer_rightBackward_W {N E D₁ D₂ : Type*}
    [Fintype N] [Fintype E] [Fintype D₁] [Fintype D₂] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool)
    (x : N × D₁ → ℝ) (W : D₂ × D₁ → ℝ) (b : D₂ → ℝ) :
    RightBackward (fun V => gnnGcnLayer src tgt selfLoops x V b)
      (fun g => transpose2D (matmul2DBwdR
        (propagate (symSrc src tgt) (symTgt src tgt) (gnnGcnCoef src tgt selfLoops) x) g)) W :=
  rightBackward_comp
    (rightBackward_comp (transpose2D_rightBackward W)
      (matmul2D_rightBackward_right _ (transpose2D W)))
    (broadcastAdd_rightBackward_left _ b)

/-- `gnn/mod.rs` `GCNConv::forward_gnn` for `b`: `broadcastAddBwdR` (row sum) is right at
every `b` (`src`, `tgt`, `selfLoops`, `x`, `W` fixed; no hypotheses). -/
theorem gnnGcnLayer_rightBackward_b {N E D₁ D₂ : Type*}
    [Fintype N] [Fintype E] [Fintype D₁] [Fintype D₂] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool)
    (x : N × D₁ → ℝ) (W : D₂ × D₁ → ℝ) (b : D₂ → ℝ) :
    RightBackward (fun c => gnnGcnLayer src tgt selfLoops x W c)
      (broadcastAddBwdR (N := N)) b :=
  broadcastAdd_rightBackward_right _ b

end ProvableContracts.Autograd
