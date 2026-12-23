import ProvableContracts.Theorems.Autograd.GraphAttention

/-!
# Graph Attention Weighted Aggregation (`gnn/message.rs` `attend`)

Proves `RightBackward` for the final weighted-sum step of single-head attention in
`gnn/message.rs` `attend` (multi-head attention runs separate independent copies per head):
`out (n, j) = ∑_{dst e = n} scale * alpha e * h (src e, j)`, for `h` with `alpha` fixed, for
`alpha` with `h` fixed, and composed with grouped softmax for the edge scores `s`.
-/

namespace ProvableContracts.Autograd

/-- `gnn/message.rs` `attend` (single head; multi-head runs separate copies): the shifted-exp
softmax with per-node max held fixed at `nodeMax dst s` has `groupSoftmaxBwd` as its right
backward step (`dst` and the shift are fixed; no hypotheses). -/
theorem attendAlpha_rightBackward {N E : Type*} [Fintype N] [Fintype E] [DecidableEq N]
    (dst : E → N) (s : E → ℝ) :
    RightBackward (attendAlphaShifted dst (nodeMax dst s))
      (groupSoftmaxBwd dst (attendAlphaShifted dst (nodeMax dst s) s)) s := by
  have heq : attendAlphaShifted dst (nodeMax dst s) = groupSoftmax dst :=
    funext fun y => funext fun e => attendAlphaShifted_eq_groupSoftmax dst (nodeMax dst s) y e
  rw [heq]; exact groupSoftmax_rightBackward dst s

/-- Last step of `gnn/message.rs` `attend` (single head; multi-head runs separate copies):
`out (n, j) = ∑_{e : dst e = n} scale * alpha e * h (src e, j)`. -/
def attendOut {N E D : Type*} [Fintype E] [DecidableEq N]
    (src dst : E → N) (scale : ℝ) (alpha : E → ℝ) (h : N × D → ℝ) (p : N × D) : ℝ :=
  ∑ e ∈ Finset.univ.filter (fun e => dst e = p.1), scale * alpha e * h (src e, p.2)

/-- Backward of the last step of `gnn/message.rs` `attend` for `alpha` (`h` fixed, single head):
`e ↦ ∑ j : D, scale * g (dst e, j) * h (src e, j)`. -/
def attendOutBwdAlpha {N E D : Type*} [Fintype D]
    (src dst : E → N) (scale : ℝ) (h g : N × D → ℝ) (e : E) : ℝ :=
  ∑ j : D, scale * g (dst e, j) * h (src e, j)

/-- Last step of `gnn/message.rs` `attend` (single head; multi-head runs separate copies):
with `alpha` fixed, `propagateBwd` with coefficients `fun e => scale * alpha e` is the right
backward step for `h` (`src`, `dst`, `scale`, `alpha` fixed; no hypotheses). -/
theorem attendOut_rightBackward_h {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src dst : E → N) (scale : ℝ) (alpha : E → ℝ) (h : N × D → ℝ) :
    RightBackward (attendOut src dst scale alpha)
      (propagateBwd src dst (fun e => scale * alpha e)) h :=
  propagate_rightBackward src dst (fun e => scale * alpha e) h

/-- Last step of `gnn/message.rs` `attend` (single head; multi-head runs separate copies):
with `h` fixed, `attendOutBwdAlpha` is the right backward step for `alpha`
(`src`, `dst`, `scale`, `h` fixed; no hypotheses). -/
theorem attendOut_rightBackward_alpha {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src dst : E → N) (scale : ℝ) (h : N × D → ℝ) (alpha : E → ℝ) :
    RightBackward (fun a => attendOut src dst scale a h)
      (attendOutBwdAlpha src dst scale h) alpha :=
  rightBackward_of_eq fun g a => by
    rw [asMap_apply, Fintype.sum_prod_type]
    calc ∑ n : N, ∑ j : D, g (n, j) * attendOut src dst scale a h (n, j)
        = ∑ n : N, ∑ j : D, ∑ e : E,
            if dst e = n then scale * g (n, j) * h (src e, j) * a e else 0 := by
          refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_
          unfold attendOut; rw [Finset.sum_filter, Finset.mul_sum]
          refine Finset.sum_congr rfl fun _ _ => ?_
          split_ifs
          · ring
          · rw [mul_zero]
      _ = ∑ n : N, ∑ e : E, ∑ j : D,
            if dst e = n then scale * g (n, j) * h (src e, j) * a e else 0 :=
          Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = ∑ e : E, ∑ n : N, ∑ j : D,
            if dst e = n then scale * g (n, j) * h (src e, j) * a e else 0 := Finset.sum_comm
      _ = ∑ e : E, attendOutBwdAlpha src dst scale h g e * a e := by
          refine Finset.sum_congr rfl fun e _ => ?_
          have hstep : ∀ n : N, (∑ j : D,
              if dst e = n then scale * g (n, j) * h (src e, j) * a e else 0) =
              if dst e = n then attendOutBwdAlpha src dst scale h g e * a e else 0 := by
            intro n
            by_cases hn : dst e = n
            · simp_rw [if_pos hn]; unfold attendOutBwdAlpha; rw [Finset.sum_mul]; simp_rw [hn]
            · simp_rw [if_neg hn]; exact Finset.sum_const_zero
          simp_rw [hstep]
          rw [Finset.sum_ite_eq, if_pos (Finset.mem_univ (dst e))]

/-- Composed softmax + aggregation in `gnn/message.rs` `attend` (single head; multi-head runs
separate copies): with `h` fixed, `groupSoftmaxBwd ∘ attendOutBwdAlpha` is the right backward
step for the edge scores `s` (`src`, `dst`, `scale`, `h`, and the max shift fixed;
no hypotheses). -/
theorem attend_rightBackward_scores {N E D : Type*}
    [Fintype N] [Fintype E] [Fintype D] [DecidableEq N]
    (src dst : E → N) (scale : ℝ) (h : N × D → ℝ) (s : E → ℝ) :
    RightBackward (fun y => attendOut src dst scale (attendAlphaShifted dst (nodeMax dst s) y) h)
      (fun g => groupSoftmaxBwd dst (attendAlphaShifted dst (nodeMax dst s) s)
        (attendOutBwdAlpha src dst scale h g)) s :=
  rightBackward_comp (attendAlpha_rightBackward dst s)
    (attendOut_rightBackward_alpha src dst scale h _)

end ProvableContracts.Autograd
