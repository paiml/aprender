import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Linear
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# LayerNorm Weight and Bias Broadcast Backward

Models the scale (`gamma`) and shift (`beta`) part of `layer_norm` and
`LayerNormBackward::backward` in `crates/aprender-train/src/autograd/ops/normalize.rs`
when each parameter has at most as many values as `x` (`1 ≤ p ≤ n`, `1 ≤ q ≤ n`).
For fixed normalized `z` of length `n`, `y_i = z_i * gamma_(i mod p) + beta_(i mod q)`.
Length-1 parameters broadcast over the row; a parameter longer than `x` is not covered
here (the models fix output length to `x.len()`). When `0 < len ≤ h`, `sum_rows(v, len)`
adds `v[i]` into `sum[i % min(h, len)]`, which equals `sum[i % len]`. All statements are
over exact reals (`ℝ`); `f32` rounding and that the Rust code follows the formula are
tested, not proved.
-/

namespace ProvableContracts.Autograd

/-- Forward scale-and-shift of fixed normalized `z` with index maps `a` (`gamma` in
`Sum.inl`) and `b` (`beta` in `Sum.inr`). -/
def lnBroadcast {ι π σ : Type*} (a : ι → π) (b : ι → σ) (z : ι → ℝ)
    (w : π ⊕ σ → ℝ) (i : ι) : ℝ :=
  z i * w (Sum.inl (a i)) + w (Sum.inr (b i))

/-- Backward step for `lnBroadcast`: `gamma` entry `j` sums `g i * z i` over `a i = j`;
`beta` entry `j` sums `g i` over `b i = j`. -/
def lnBroadcastBwd {ι π σ : Type*} [Fintype ι] [DecidableEq π] [DecidableEq σ]
    (a : ι → π) (b : ι → σ) (z : ι → ℝ) (g : ι → ℝ) : π ⊕ σ → ℝ
  | Sum.inl j => ∑ i ∈ Finset.univ.filter (fun i => a i = j), g i * z i
  | Sum.inr j => ∑ i ∈ Finset.univ.filter (fun i => b i = j), g i

private lemma asMap_apply {κ : Type*} [Fintype κ] (u v : κ → ℝ) :
    asMap u v = ∑ j, u j * v j := by simp [asMap]

private lemma sum_filter_mul {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ]
    (m : ι → κ) (c : ι → ℝ) (v : κ → ℝ) :
    ∑ j : κ, (∑ i ∈ Finset.univ.filter (fun i => m i = j), c i) * v j =
      ∑ i : ι, c i * v (m i) := by
  simp_rw [Finset.sum_mul, Finset.sum_filter]; rw [Finset.sum_comm]; simp

private lemma rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    {F : (ι → ℝ) → κ → ℝ} {b₁ b₂ : (κ → ℝ) → ι → ℝ} {w : ι → ℝ}
    (h₁ : RightBackward F b₁ w) (h₂ : RightBackward F b₂ w) (g : κ → ℝ) (k : ι) :
    b₁ g k = b₂ g k := by
  have hk := congrArg (fun L => L (fun j => if j = k then (1 : ℝ) else 0))
    ((h₁ g).unique (h₂ g))
  have hs : ∀ f : ι → ℝ, (∑ j : ι, f j * if j = k then (1 : ℝ) else 0) = f k := fun f => by
    rw [Finset.sum_eq_single k]
    · simp
    · intro j _ hjk; simp [hjk]
    · intro hk'; exact absurd (Finset.mem_univ k) hk'
  simp only [asMap_apply] at hk; rw [hs (b₁ g), hs (b₂ g)] at hk; exact hk

/-- Models `layer_norm` and `LayerNormBackward::backward` in
`crates/aprender-train/src/autograd/ops/normalize.rs` when each parameter has at most as
many values as `x` (`1 ≤ |π| ≤ |ι|` and `1 ≤ |σ| ≤ |ι|`). A weight or bias longer than
`x` is not covered: `lnBroadcast` models an output indexed by `ι` (as many values as `x`),
whereas `layer_norm` differs when a parameter is longer than `x`. For `lnBroadcast` itself,
no numeric hypotheses: exact for all finite sizes, index maps `a`, `b`, `z`, and `w`. -/
theorem lnBroadcast_rightBackward {ι π σ : Type*}
    [Fintype ι] [Fintype π] [Fintype σ] [DecidableEq π] [DecidableEq σ]
    (a : ι → π) (b : ι → σ) (z : ι → ℝ) (w : π ⊕ σ → ℝ) :
    RightBackward (lnBroadcast a b z) (lnBroadcastBwd a b z) w := by
  intro g
  have hfun : (fun y : π ⊕ σ → ℝ => ∑ i : ι, g i * lnBroadcast a b z y i) =
      ⇑(asMap (lnBroadcastBwd a b z g)) := by
    funext y
    rw [asMap_apply, Fintype.sum_sum_type]
    simp only [lnBroadcastBwd]
    rw [sum_filter_mul a (fun i => g i * z i) (fun j => y (Sum.inl j)),
      sum_filter_mul b g (fun j => y (Sum.inr j)), ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold lnBroadcast; ring
  rw [hfun]; exact (asMap (lnBroadcastBwd a b z g)).hasFDerivAt

/-- Models modulo-indexed `layer_norm` / `LayerNormBackward::backward` (`sum_rows` on one
row of length `n` at least `p` and `q`, where `0 < len ≤ n` gives
`i % min(n, len) = i % len`) in `crates/aprender-train/src/autograd/ops/normalize.rs`.
Parameters longer than `x` (`p > n` or `q > n`) are not covered: `lnBroadcast` models an
output of length `n`, whereas `layer_norm` differs when a parameter is longer than `x`.
Hypotheses `hp : 0 < p`, `hq : 0 < q` require non-empty `gamma`, `beta`; with length `0`,
the forward broadcast executes `i % len` (panicking) only for a row of two or more
elements, while `sum_rows` never reaches `i % min(n, len)` and returns an empty vector. -/
theorem lnBroadcastMod_rightBackward {n p q : ℕ} (hp : 0 < p) (hq : 0 < q)
    (z : Fin n → ℝ) (w : Fin p ⊕ Fin q → ℝ) :
    RightBackward
      (lnBroadcast (fun i : Fin n => (⟨i.val % p, Nat.mod_lt i.val hp⟩ : Fin p))
        (fun i : Fin n => (⟨i.val % q, Nat.mod_lt i.val hq⟩ : Fin q)) z)
      (lnBroadcastBwd (fun i : Fin n => (⟨i.val % p, Nat.mod_lt i.val hp⟩ : Fin p))
        (fun i : Fin n => (⟨i.val % q, Nat.mod_lt i.val hq⟩ : Fin q)) z) w :=
  lnBroadcast_rightBackward _ _ z w

example :
    let a : Fin 3 → Fin 1 := fun i => ⟨i.val % 1, Nat.mod_lt i.val Nat.one_pos⟩
    let b : Fin 3 → Fin 4 := fun i => ⟨i.val % 4, Nat.mod_lt i.val (by omega)⟩
    RightBackward (lnBroadcast a b fun _ => 1) (lnBroadcastBwd a b fun _ => 1) (fun _ => 0) :=
  lnBroadcastMod_rightBackward (n := 3) (p := 1) (q := 4)
    Nat.one_pos (by omega) (fun _ => 1) (fun _ => 0)

/-- Models the scalar-broadcast (`p = q = 1`) case of `LayerNormBackward::backward` in
`crates/aprender-train/src/autograd/ops/normalize.rs`: weight gradient is `∑ i, g i * z i`
and bias gradient is `∑ i, g i`. No numeric hypotheses. -/
theorem lnBroadcastBwd_one {n : ℕ} (a b : Fin n → Fin 1) (z g : Fin n → ℝ) :
    lnBroadcastBwd a b z g (Sum.inl 0) = (∑ i : Fin n, g i * z i) ∧
    lnBroadcastBwd a b z g (Sum.inr 0) = ∑ i : Fin n, g i := by
  have h0 : ∀ (f : Fin n → Fin 1) (i : Fin n), f i = 0 :=
    fun f i => Fin.ext (Nat.lt_one_iff.mp (f i).isLt)
  constructor <;> simp only [lnBroadcastBwd]
  · rw [Finset.filter_true_of_mem fun i _ => h0 a i]
  · rw [Finset.filter_true_of_mem fun i _ => h0 b i]

/-- Refutes the old bias bug in `LayerNormBackward::backward`
(`crates/aprender-train/src/autograd/ops/normalize.rs`): for length `2` and `p = q = 1`,
returning `g 0` for `beta` (with the right weight sum) is never `RightBackward` for any
`z`, `w`. No numeric hypotheses. -/
theorem lnBroadcastOldBias_not_rightBackward (z : Fin 2 → ℝ) (w : Fin 1 ⊕ Fin 1 → ℝ) :
    ¬ RightBackward
      (lnBroadcast (fun _ : Fin 2 => (0 : Fin 1)) (fun _ : Fin 2 => (0 : Fin 1)) z)
      (fun g => Sum.elim (fun _ => ∑ i : Fin 2, g i * z i) (fun _ => g 0)) w := by
  intro hbad
  have hgood := lnBroadcast_rightBackward (fun _ : Fin 2 => (0 : Fin 1)) (fun _ => 0) z w
  have heq := rightBackward_unique hgood hbad (fun _ => 1) (Sum.inr 0)
  rw [(lnBroadcastBwd_one (fun _ : Fin 2 => (0 : Fin 1)) (fun _ => 0) z (fun _ => 1)).2] at heq
  simp only [Sum.elim_inr] at heq; rw [Fin.sum_univ_two] at heq; linarith

/-- Refutes the old weight bug in `LayerNormBackward::backward`
(`crates/aprender-train/src/autograd/ops/normalize.rs`): for length `2` and `p = q = 1`,
returning `g 0 * z 0` for `gamma` (with the right bias sum) fails `RightBackward` when
`hz : z 1 ≠ 0`. When `z 1 = 0`, the dropped term `g 1 * z 1` is `0` so the bug is masked. -/
theorem lnBroadcastOldWeight_not_rightBackward (z : Fin 2 → ℝ) (hz : z 1 ≠ 0)
    (w : Fin 1 ⊕ Fin 1 → ℝ) :
    ¬ RightBackward
      (lnBroadcast (fun _ : Fin 2 => (0 : Fin 1)) (fun _ : Fin 2 => (0 : Fin 1)) z)
      (fun g => Sum.elim (fun _ => g 0 * z 0) (fun _ => ∑ i : Fin 2, g i)) w := by
  intro hbad
  have hgood := lnBroadcast_rightBackward (fun _ : Fin 2 => (0 : Fin 1)) (fun _ => 0) z w
  have heq := rightBackward_unique hgood hbad (fun _ => 1) (Sum.inl 0)
  rw [(lnBroadcastBwd_one (fun _ : Fin 2 => (0 : Fin 1)) (fun _ => 0) z (fun _ => 1)).1] at heq
  simp only [Sum.elim_inl] at heq; rw [Fin.sum_univ_two] at heq; exact hz (by linarith)

example :
    let z : Fin 2 → ℝ := fun i => 2 * (i.val : ℝ) - 1
    ¬ RightBackward (lnBroadcast (fun _ : Fin 2 => (0 : Fin 1)) (fun _ => (0 : Fin 1)) z)
      (fun g => Sum.elim (fun _ => g 0 * z 0) (fun _ => ∑ i : Fin 2, g i)) (fun _ => 0) :=
  lnBroadcastOldWeight_not_rightBackward (fun i : Fin 2 => 2 * (i.val : ℝ) - 1)
    (by change (2 : ℝ) * ((1 : ℕ) : ℝ) - 1 ≠ 0; rw [Nat.cast_one]; intro h; linarith)
    (fun _ => 0)

end ProvableContracts.Autograd
