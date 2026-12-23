import ProvableContracts.Theorems.Autograd.GraphLayers
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Mean Aggregation and GCN Degree Normalization Backward Steps

Proves `RightBackward` for `gnn/message.rs` `mean_rows` (divisor `max count 1`, giving `0` for
isolated nodes) and both GCN normalization variants with coefficients held fixed:
- `gnn/mod.rs` `gcn_edges` (counts both ends, self-loop once, symmetrized edges)
- `nn/gnn/mod.rs` `GCNConv::forward` (in-degrees, `0` for degree `0`, times edge weight, `1`
  without `normalize`).
-/

namespace ProvableContracts.Autograd

/-- Number of edges with target `i` (`list.len()` in `gnn/message.rs` `mean_rows` and
`AdjacencyMatrix::in_degrees` in `nn/gnn/mod.rs`). -/
def inCount {T E : Type*} [Fintype E] [DecidableEq T] (tgt : E → T) (i : T) : ℕ :=
  (Finset.univ.filter (fun e => tgt e = i)).card

/-- `gnn/message.rs` `mean_rows`: mean of `x (src e, p.2)` over edges with `tgt e = p.1`,
dividing by `max (inCount tgt p.1) 1` so an isolated node gives `0`. -/
noncomputable def meanRows {S T E D : Type*} [Fintype E] [DecidableEq T]
    (src : E → S) (tgt : E → T) (x : S × D → ℝ) (p : T × D) : ℝ :=
  (∑ e ∈ Finset.univ.filter (fun e => tgt e = p.1), x (src e, p.2)) /
    ((max (inCount tgt p.1) 1 : ℕ) : ℝ)

/-- Backward of `gnn/message.rs` `mean_rows`: sends `g (tgt e, p.2) / max count 1` back. -/
noncomputable def meanRowsBwd {S T E D : Type*} [Fintype E] [DecidableEq S] [DecidableEq T]
    (src : E → S) (tgt : E → T) (g : T × D → ℝ) (p : S × D) : ℝ :=
  ∑ e ∈ Finset.univ.filter (fun e => src e = p.1),
    g (tgt e, p.2) / ((max (inCount tgt (tgt e)) 1 : ℕ) : ℝ)

/-- `gnn/message.rs` `mean_rows`: a node `i` with no incoming edges gives `0`; when at least
one edge arrives, the output divides the incoming sum by `inCount tgt i` (`src`, `tgt`, `x`
fixed; no hypotheses). -/
theorem meanRows_empty_or_mean {S T E D : Type*} [Fintype E] [DecidableEq T]
    (src : E → S) (tgt : E → T) (x : S × D → ℝ) (i : T) (d : D) :
    ((∀ e, tgt e ≠ i) → meanRows src tgt x (i, d) = 0) ∧
      ((∃ e, tgt e = i) → meanRows src tgt x (i, d) =
        (∑ e ∈ Finset.univ.filter (fun e => tgt e = i), x (src e, d)) /
          (inCount tgt i : ℝ)) := by
  refine ⟨fun h => ?_, fun ⟨e, he⟩ => ?_⟩
  · unfold meanRows
    rw [Finset.sum_eq_zero fun e' he' => absurd (Finset.mem_filter.mp he').2 (h e'), zero_div]
  · unfold meanRows
    have h1 : 1 ≤ inCount tgt i :=
      Finset.card_pos.mpr ⟨e, Finset.mem_filter.mpr ⟨Finset.mem_univ e, he⟩⟩
    rw [max_eq_left h1]

/-- `gnn/message.rs` `mean_rows`: `meanRowsBwd src tgt` is the right backward step of
`meanRows src tgt` at every `x` (`src`, `tgt` fixed; no hypotheses). -/
theorem meanRows_rightBackward {S T E D : Type*}
    [Fintype S] [Fintype T] [Fintype E] [Fintype D] [DecidableEq S] [DecidableEq T]
    (src : E → S) (tgt : E → T) (x : S × D → ℝ) :
    RightBackward (meanRows src tgt) (meanRowsBwd src tgt) x := by
  have h := rightBackward_comp (propagate_rightBackward src tgt (fun _ => (1 : ℝ)) x)
    (elemScale_rightBackward (fun p : T × D => 1 / ((max (inCount tgt p.1) 1 : ℕ) : ℝ)) _)
  have hF : (fun y => elemScale (fun p : T × D => 1 / ((max (inCount tgt p.1) 1 : ℕ) : ℝ))
      (propagate src tgt (fun _ => 1) y)) = meanRows src tgt := by
    funext y p; dsimp only [elemScale, propagate, meanRows]
    simp_rw [one_mul]; rw [one_div, mul_comm, div_eq_mul_inv]
  have hB : (fun g => propagateBwd src tgt (fun _ => (1 : ℝ))
      (elemScale (fun p : T × D => 1 / ((max (inCount tgt p.1) 1 : ℕ) : ℝ)) g)) =
      meanRowsBwd src tgt := by
    funext g p; dsimp only [propagateBwd, elemScale, meanRowsBwd]
    refine Finset.sum_congr rfl fun _ _ => ?_
    rw [one_mul, one_div, mul_comm, div_eq_mul_inv]
  rwa [hF, hB] at h

/-- Source node of a symmetrized edge in `N ⊕ (E ⊕ E)`: self-loop, forward, reverse. -/
def symSrc {N E : Type*} (src tgt : E → N) : N ⊕ (E ⊕ E) → N
  | Sum.inl i => i
  | Sum.inr (Sum.inl e) => src e
  | Sum.inr (Sum.inr e) => tgt e

/-- Target node of a symmetrized edge in `N ⊕ (E ⊕ E)`. -/
def symTgt {N E : Type*} (src tgt : E → N) : N ⊕ (E ⊕ E) → N
  | Sum.inl i => i
  | Sum.inr (Sum.inl e) => tgt e
  | Sum.inr (Sum.inr e) => src e

/-- `gnn/mod.rs` `gcn_edges` degree: counts `1` for the self-loop if `selfLoops`, plus both
endpoints of every edge in `edge_index`. -/
def gnnGcnDegree {N E : Type*} [Fintype E] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool) (i : N) : ℝ :=
  (if selfLoops then (1 : ℝ) else 0) +
    ((Finset.univ.filter (fun e => src e = i)).card : ℝ) +
    ((Finset.univ.filter (fun e => tgt e = i)).card : ℝ)

/-- `gnn/mod.rs` `gcn_edges` symmetric normalization factor `1 / max (√d_i) 1e-6`. -/
noncomputable def gnnGcnNorm {N E : Type*} [Fintype E] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool) (i : N) : ℝ :=
  1 / max (Real.sqrt (gnnGcnDegree src tgt selfLoops i)) (1 / 1000000)

/-- `gnn/mod.rs` `gcn_edges` edge coefficients on `N ⊕ (E ⊕ E)`: `norm i * norm i` on
self-loops when `selfLoops` (else `0`), and `norm (src e) * norm (tgt e)` on both ends. -/
noncomputable def gnnGcnCoef {N E : Type*} [Fintype E] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool) : N ⊕ (E ⊕ E) → ℝ
  | Sum.inl i => if selfLoops then
      gnnGcnNorm src tgt selfLoops i * gnnGcnNorm src tgt selfLoops i else 0
  | Sum.inr (Sum.inl e) =>
      gnnGcnNorm src tgt selfLoops (src e) * gnnGcnNorm src tgt selfLoops (tgt e)
  | Sum.inr (Sum.inr e) =>
      gnnGcnNorm src tgt selfLoops (src e) * gnnGcnNorm src tgt selfLoops (tgt e)

/-- `gnn/mod.rs` `gcn_edges`: symmetrized edge weights make `propagateBwd` equal `propagate`
(`src`, `tgt`, `selfLoops` fixed; no hypotheses). -/
theorem gnnGcnPropagate_bwd_eq_fwd {N E D : Type*} [Fintype N] [Fintype E] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool) (g : N × D → ℝ) (p : N × D) :
    propagateBwd (symSrc src tgt) (symTgt src tgt) (gnnGcnCoef src tgt selfLoops) g p =
      propagate (symSrc src tgt) (symTgt src tgt) (gnnGcnCoef src tgt selfLoops) g p := by
  unfold propagateBwd propagate
  rw [Finset.sum_filter, Finset.sum_filter]
  simp only [Fintype.sum_sum_type, symSrc, symTgt, gnnGcnCoef]
  congr 1; exact add_comm _ _

/-- `gnn/mod.rs` `gcn_edges` with `propagate`: with degrees and coefficients held fixed,
`propagateBwd` (equal to `propagate`) is the right backward step at every `x`
(`src`, `tgt`, `selfLoops` fixed; no hypotheses). -/
theorem gnnGcn_rightBackward {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src tgt : E → N) (selfLoops : Bool) (x : N × D → ℝ) :
    RightBackward
      (propagate (symSrc src tgt) (symTgt src tgt) (gnnGcnCoef src tgt selfLoops))
      (propagateBwd (symSrc src tgt) (symTgt src tgt) (gnnGcnCoef src tgt selfLoops)) x :=
  propagate_rightBackward _ _ _ x

/-- `nn/gnn/mod.rs` `GCNConv::forward` normalization: `1 / √(in_degree i)` if `> 0`, else `0`. -/
noncomputable def nnGcnNorm {N E : Type*} [Fintype E] [DecidableEq N]
    (tgt : E → N) (i : N) : ℝ :=
  if 0 < inCount tgt i then 1 / Real.sqrt (inCount tgt i : ℝ) else 0

/-- `nn/gnn/mod.rs` `GCNConv::forward` normalization: zero in-degree (`∀ e, tgt e ≠ i`) gives
`0`; positive in-degree (`∃ e, tgt e = i`) gives `1 / √(inCount tgt i)` (`tgt` fixed;
no hypotheses). -/
theorem nnGcnNorm_cases {N E : Type*} [Fintype E] [DecidableEq N]
    (tgt : E → N) (i : N) :
    ((∀ e, tgt e ≠ i) → nnGcnNorm tgt i = 0) ∧
      ((∃ e, tgt e = i) → nnGcnNorm tgt i = 1 / Real.sqrt (inCount tgt i : ℝ)) := by
  refine ⟨fun h => ?_, fun ⟨e, he⟩ => ?_⟩
  · unfold nnGcnNorm inCount
    have hempty : Finset.univ.filter (fun e => tgt e = i) = ∅ := by ext e; simp [h e]
    rw [hempty, Finset.card_empty]; exact if_neg (lt_irrefl 0)
  · unfold nnGcnNorm
    have hpos : 0 < inCount tgt i :=
      Finset.card_pos.mpr ⟨e, Finset.mem_filter.mpr ⟨Finset.mem_univ e, he⟩⟩
    exact if_pos hpos

/-- `nn/gnn/mod.rs` `GCNConv::forward` edge coefficients (for `adj_normalized`, after optional
`add_self_loops`): `norm (src e) * norm (tgt e) * edgeWeight e` when `normalize`, else `1`. -/
noncomputable def nnGcnCoef {N E : Type*} [Fintype E] [DecidableEq N]
    (src tgt : E → N) (edgeWeight : E → ℝ) (normalize : Bool) (e : E) : ℝ :=
  if normalize then nnGcnNorm tgt (src e) * nnGcnNorm tgt (tgt e) * edgeWeight e else 1

/-- `nn/gnn/mod.rs` `GCNConv::forward` propagation: with `in_degrees`, `edgeWeight`, and
`normalize` fixed, `propagateBwd` with `nnGcnCoef` is the right backward step at every `x`
(`src`, `tgt`, `edgeWeight`, `normalize` fixed; no hypotheses). -/
theorem nnGcn_rightBackward {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src tgt : E → N) (edgeWeight : E → ℝ) (normalize : Bool) (x : N × D → ℝ) :
    RightBackward
      (propagate src tgt (nnGcnCoef src tgt edgeWeight normalize))
      (propagateBwd src tgt (nnGcnCoef src tgt edgeWeight normalize)) x :=
  propagate_rightBackward src tgt _ x

end ProvableContracts.Autograd
