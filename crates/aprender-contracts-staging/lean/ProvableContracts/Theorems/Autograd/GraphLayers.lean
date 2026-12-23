import ProvableContracts.Theorems.Autograd.Compose
import ProvableContracts.Theorems.Autograd.Linear

/-!
# Graph Message-Passing Primitives: Index Movement and Propagation

Proves `RightBackward` for `autograd/by_index.rs` (`take`, `gather_rows`, `scatter_add_rows`,
each row op being the other's backward step) and `gnn/message.rs` `propagate`, for every finite
graph including self-loops and parallel edges.

Note: `autograd/by_index.rs` (`take`, `TakeBackward`, `gather_rows`, `scatter_add_rows`,
`ScatterAddRowsBackward`), `gnn/message.rs`, and the repaired graph-layer calls live on the
repair branch `fix/graph-layers-learn-all`, not in this worktree.
-/

namespace ProvableContracts.Autograd

/-- `autograd/by_index.rs` `take`: `out o = x i` when `picks o = some i`, else `0`. -/
def take {I O : Type*} (picks : O → Option I) (x : I → ℝ) (o : O) : ℝ :=
  match picks o with
  | some i => x i
  | none => 0

/-- `autograd/by_index.rs` `TakeBackward`: adds `g o` into every index `i` picked by `o`. -/
def takeBwd {I O : Type*} [Fintype O] [DecidableEq I]
    (picks : O → Option I) (g : O → ℝ) (i : I) : ℝ :=
  ∑ o ∈ Finset.univ.filter (fun o => picks o = some i), g o

/-- Transpose identity for `autograd/by_index.rs` `take`/`TakeBackward` (`picks` fixed). -/
lemma take_transpose {I O : Type*} [Fintype I] [Fintype O] [DecidableEq I]
    (picks : O → Option I) (g : O → ℝ) (y : I → ℝ) :
    ∑ o : O, g o * take picks y o = asMap (takeBwd picks g) y := by
  rw [asMap_apply]
  calc ∑ o : O, g o * take picks y o
      = ∑ o : O, ∑ i : I, if picks o = some i then g o * y i else 0 := by
        refine Finset.sum_congr rfl fun o _ => ?_
        cases hp : picks o with
        | none => simp [take, hp]
        | some _ => simp [take, hp]
    _ = ∑ i : I, ∑ o : O, if picks o = some i then g o * y i else 0 := Finset.sum_comm
    _ = ∑ i : I, takeBwd picks g i * y i := by
        refine Finset.sum_congr rfl fun _ _ => ?_
        unfold takeBwd
        rw [Finset.sum_filter, Finset.sum_mul]
        refine Finset.sum_congr rfl fun _ _ => ?_
        split_ifs
        · rfl
        · rw [zero_mul]

/-- `autograd/by_index.rs` `take` / `TakeBackward`: `takeBwd picks` is the right backward
step of `take picks` at every `x` (`picks` fixed; no hypotheses). -/
theorem take_rightBackward {I O : Type*} [Fintype I] [Fintype O] [DecidableEq I]
    (picks : O → Option I) (x : I → ℝ) :
    RightBackward (take picks) (takeBwd picks) x :=
  rightBackward_of_eq (take_transpose picks)

/-- Adjoint of `autograd/by_index.rs` `take`: `take picks` is the right backward step of
`takeBwd picks` at every `x` (`picks` fixed; no hypotheses). -/
theorem takeBwd_rightBackward {I O : Type*} [Fintype I] [Fintype O] [DecidableEq I]
    (picks : O → Option I) (x : O → ℝ) :
    RightBackward (takeBwd picks) (take picks) x :=
  rightBackward_of_eq fun g y => by
    rw [asMap_apply]
    calc ∑ i : I, g i * takeBwd picks y i
        = ∑ i : I, takeBwd picks y i * g i := Finset.sum_congr rfl fun _ _ => mul_comm _ _
      _ = asMap (takeBwd picks y) g := (asMap_apply _ _).symm
      _ = ∑ o : O, y o * take picks g o := (take_transpose picks y g).symm
      _ = ∑ o : O, take picks g o * y o := Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- `autograd/by_index.rs` `gather_rows`: row `r` of the output is row `rows r` of `x`. -/
def gatherRows {N R D : Type*} (rows : R → N) (x : N × D → ℝ) (p : R × D) : ℝ :=
  x (rows p.1, p.2)

/-- `autograd/by_index.rs` `scatter_add_rows`: adds each row `r` of `x` into row `rows r`. -/
def scatterAddRows {N R D : Type*} [Fintype R] [DecidableEq N]
    (rows : R → N) (x : R × D → ℝ) (p : N × D) : ℝ :=
  ∑ r ∈ Finset.univ.filter (fun r => rows r = p.1), x (r, p.2)

/-- `TakeBackward` on row-gather picks equals `scatterAddRows` (`autograd/by_index.rs`
`gather_rows` and `scatter_add_rows`; `rows` fixed; no hypotheses). -/
lemma takeBwd_gather_eq_scatterAddRows {N R D : Type*}
    [Fintype R] [Fintype D] [DecidableEq N] [DecidableEq D]
    (rows : R → N) (g : R × D → ℝ) (p : N × D) :
    takeBwd (fun q : R × D => some (rows q.1, q.2)) g p = scatterAddRows rows g p := by
  rcases p with ⟨i, d⟩
  unfold takeBwd scatterAddRows
  rw [Finset.sum_filter, Finset.sum_filter, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun r _ => ?_
  by_cases hr : rows r = i
  · simp [hr]
  · simp [hr]

/-- `autograd/by_index.rs` `gather_rows`: `scatterAddRows rows` is the right backward step of
`gatherRows rows` at every `x` (`rows` fixed; no hypotheses; special case of `take`). -/
theorem gatherRows_rightBackward {N R D : Type*}
    [Fintype N] [Fintype R] [Fintype D] [DecidableEq N]
    (rows : R → N) (x : N × D → ℝ) :
    RightBackward (gatherRows rows) (scatterAddRows rows) x := by
  letI : DecidableEq D := fun a b => Classical.propDecidable (a = b)
  have hF : gatherRows rows = take (fun q : R × D => some (rows q.1, q.2)) := rfl
  have hB : scatterAddRows rows = takeBwd (fun q : R × D => some (rows q.1, q.2)) :=
    funext fun g => funext fun p => (takeBwd_gather_eq_scatterAddRows rows g p).symm
  rw [hF, hB]
  exact take_rightBackward _ x

/-- `autograd/by_index.rs` `scatter_add_rows` / `ScatterAddRowsBackward`: `gatherRows rows` is
the right backward step of `scatterAddRows rows` at every `x` (`rows` fixed; no hypotheses;
special case of `takeBwd`, adjoint to `gatherRows`). -/
theorem scatterAddRows_rightBackward {N R D : Type*}
    [Fintype N] [Fintype R] [Fintype D] [DecidableEq N]
    (rows : R → N) (x : R × D → ℝ) :
    RightBackward (scatterAddRows rows) (gatherRows rows) x := by
  letI : DecidableEq D := fun a b => Classical.propDecidable (a = b)
  have hF : scatterAddRows rows = takeBwd (fun q : R × D => some (rows q.1, q.2)) :=
    funext fun g => funext fun p => (takeBwd_gather_eq_scatterAddRows rows g p).symm
  have hB : gatherRows rows = take (fun q : R × D => some (rows q.1, q.2)) := rfl
  rw [hF, hB]
  exact takeBwd_rightBackward _ x

/-- Element-wise scaling by fixed `w` (`autograd/ops/mod.rs` `Tensor::mul`, second input fixed). -/
def elemScale {ι : Type*} (w : ι → ℝ) (x : ι → ℝ) (i : ι) : ℝ :=
  w i * x i

/-- `autograd/ops/mod.rs` `Tensor::mul` / `autograd/grad_fn.rs` `MulBackward` with `w` fixed:
`elemScale w` is its own right backward step at every `x` (`w` fixed; no hypotheses). -/
theorem elemScale_rightBackward {ι : Type*} [Fintype ι] (w x : ι → ℝ) :
    RightBackward (elemScale w) (elemScale w) x :=
  rightBackward_of_eq fun g y => by
    rw [asMap_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp only [elemScale]; rw [← mul_assoc, mul_comm (g i) (w i)]

/-- `gnn/message.rs` `propagate`: target node `p.1` sums `c e * x (src e, p.2)` over edges
with `tgt e = p.1`. -/
def propagate {S T E D : Type*} [Fintype E] [DecidableEq T]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (x : S × D → ℝ) (p : T × D) : ℝ :=
  ∑ e ∈ Finset.univ.filter (fun e => tgt e = p.1), c e * x (src e, p.2)

/-- Backward formula of `gnn/message.rs` `propagate`: source node `p.1` sums
`c e * g (tgt e, p.2)` over edges with `src e = p.1`. -/
def propagateBwd {S T E D : Type*} [Fintype E] [DecidableEq S]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (g : T × D → ℝ) (p : S × D) : ℝ :=
  ∑ e ∈ Finset.univ.filter (fun e => src e = p.1), c e * g (tgt e, p.2)

/-- `gnn/message.rs` `propagate`: for every graph (loops and parallel edges included) and fixed
`c`, `propagateBwd src tgt c` is the right backward step of `propagate src tgt c` at every `x`
(`src`, `tgt`, `c` fixed; no hypotheses). -/
theorem propagate_rightBackward {S T E D : Type*}
    [Fintype S] [Fintype T] [Fintype E] [Fintype D] [DecidableEq S] [DecidableEq T]
    (src : E → S) (tgt : E → T) (c : E → ℝ) (x : S × D → ℝ) :
    RightBackward (propagate src tgt c) (propagateBwd src tgt c) x :=
  rightBackward_comp
    (rightBackward_comp (gatherRows_rightBackward src x)
      (elemScale_rightBackward (fun q : E × D => c q.1) _))
    (scatterAddRows_rightBackward tgt _)

end ProvableContracts.Autograd
