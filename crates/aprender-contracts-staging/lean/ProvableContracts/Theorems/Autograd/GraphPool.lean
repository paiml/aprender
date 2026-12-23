import ProvableContracts.Theorems.Autograd.GraphNorm

/-!
# Global Graph Pooling Backward Steps (`gnn/accumulate.rs`)

Proves `RightBackward` for `gnn/accumulate.rs` `global_sum_pool` and `global_mean_pool` as
special cases of `scatterAddRows` and `meanRows`, including that an empty graph gives `0`.
-/

namespace ProvableContracts.Autograd

/-- `gnn/accumulate.rs` `global_sum_pool`: sums `x (i, p.2)` over all nodes `i` assigned to
graph `p.1`. An empty graph receives `0`. -/
def globalSumPool {N G D : Type*} [Fintype N] [DecidableEq G]
    (graph : N → G) (x : N × D → ℝ) (p : G × D) : ℝ :=
  scatterAddRows graph x p

/-- `gnn/accumulate.rs` `global_sum_pool`: an empty graph (`h : ∀ i, graph i ≠ k`) produces `0`
(`graph`, `x` fixed; when `h` fails, `globalSumPool` evaluates its defining sum). -/
theorem globalSumPool_empty {N G D : Type*} [Fintype N] [DecidableEq G]
    (graph : N → G) (x : N × D → ℝ) (k : G) (d : D) (h : ∀ i, graph i ≠ k) :
    globalSumPool graph x (k, d) = 0 :=
  Finset.sum_eq_zero fun i hi => absurd (Finset.mem_filter.mp hi).2 (h i)

example : globalSumPool (fun _ : Fin 1 => (0 : Fin 2))
    (fun _ : Fin 1 × Fin 1 => (5 : ℝ)) (1, 0) = 0 :=
  globalSumPool_empty _ _ 1 0 fun _ => by decide

/-- `gnn/accumulate.rs` `global_sum_pool`: `gatherRows graph` is the right backward step at
every `x` (`graph` is fixed; no hypotheses). Special case of `scatterAddRows_rightBackward`. -/
theorem globalSumPool_rightBackward {N G D : Type*}
    [Fintype N] [Fintype G] [Fintype D] [DecidableEq G]
    (graph : N → G) (x : N × D → ℝ) :
    RightBackward (globalSumPool graph) (gatherRows graph) x :=
  scatterAddRows_rightBackward graph x

/-- `gnn/accumulate.rs` `global_mean_pool`: mean of `x (i, p.2)` over all nodes `i` assigned
to graph `p.1`, dividing by `max count 1` so an empty graph gives `0`. -/
noncomputable def globalMeanPool {N G D : Type*} [Fintype N] [DecidableEq G]
    (graph : N → G) (x : N × D → ℝ) (p : G × D) : ℝ :=
  meanRows id graph x p

/-- Backward formula of `gnn/accumulate.rs` `global_mean_pool`: node `i` receives
`g (graph i, p.2) / max (inCount graph (graph i)) 1`. -/
noncomputable def globalMeanPoolBwd {N G D : Type*} [Fintype N] [DecidableEq G]
    (graph : N → G) (g : G × D → ℝ) (p : N × D) : ℝ :=
  g (graph p.1, p.2) / ((max (inCount graph (graph p.1)) 1 : ℕ) : ℝ)

/-- `gnn/accumulate.rs` `global_mean_pool`: an empty graph (`∀ i, graph i ≠ k`) gives `0`; a
nonempty graph (`∃ i, graph i = k`) divides the node sum by `inCount graph k` (`graph`, `x`
fixed; no hypotheses). -/
theorem globalMeanPool_empty_or_mean {N G D : Type*} [Fintype N] [DecidableEq G]
    (graph : N → G) (x : N × D → ℝ) (k : G) (d : D) :
    ((∀ i, graph i ≠ k) → globalMeanPool graph x (k, d) = 0) ∧
      ((∃ i, graph i = k) → globalMeanPool graph x (k, d) =
        (∑ i ∈ Finset.univ.filter (fun i => graph i = k), x (i, d)) /
          (inCount graph k : ℝ)) :=
  meanRows_empty_or_mean id graph x k d

/-- `gnn/accumulate.rs` `global_mean_pool`: `globalMeanPoolBwd graph` is the right backward
step at every `x` (`graph` is fixed; no hypotheses). Special case of `meanRows_rightBackward`. -/
theorem globalMeanPool_rightBackward {N G D : Type*}
    [Fintype N] [Fintype G] [Fintype D] [DecidableEq G]
    (graph : N → G) (x : N × D → ℝ) :
    RightBackward (globalMeanPool graph) (globalMeanPoolBwd graph) x := by
  letI : DecidableEq N := fun a b => Classical.propDecidable (a = b)
  have h := meanRows_rightBackward id graph x
  have hB : meanRowsBwd (D := D) id graph = globalMeanPoolBwd graph := by
    funext g p
    unfold meanRowsBwd globalMeanPoolBwd
    rw [Finset.sum_filter]
    dsimp only [id]
    simp
  rwa [hB] at h

end ProvableContracts.Autograd
