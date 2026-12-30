import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # Pool, Flatten & Embedding Backward Gradflow (`pool-flatten-embedding-backward-gradflow-v1.yaml`) -/
namespace ProvableContracts.Theorems.Training.PoolFlattenEmbeddingGradflow
open Finset

def flattenFwd {B R C : ℕ} (x : Fin B → Fin R → Fin C → ℝ) (b : Fin B) (k : Fin (R * C)) : ℝ :=
  x b (finProdFinEquiv.symm k).1 (finProdFinEquiv.symm k).2
def flattenBwd {B R C : ℕ} (g : Fin B → Fin (R * C) → ℝ) (b : Fin B) (r : Fin R) (c : Fin C) : ℝ :=
  g b (finProdFinEquiv (r, c))
noncomputable def maxPool1dFwd {Lin Lout K : ℕ} (hK : 0 < K)
    (win : Fin Lout → Fin K → Fin Lin) (x : Fin Lin → ℝ) (w : Fin Lout) : ℝ :=
  Finset.univ.sup' ⟨⟨0, hK⟩, Finset.mem_univ _⟩ (fun k => x (win w k))
def maxPool1dBwd {Lin Lout : ℕ} (argmax : Fin Lout → Fin Lin) (g : Fin Lout → ℝ) (i : Fin Lin) : ℝ :=
  ∑ w : Fin Lout, if argmax w = i then g w else 0
noncomputable def maxPool2dFwd {C H W Ho Wo Kh Kw : ℕ} (hKh : 0 < Kh) (hKw : 0 < Kw)
    (win : Fin Ho → Fin Wo → Fin Kh → Fin Kw → Fin H × Fin W) (x : Fin C → Fin H × Fin W → ℝ) (c : Fin C) (oh : Fin Ho) (ow : Fin Wo) : ℝ :=
  Finset.univ.sup' ⟨(⟨0, hKh⟩, ⟨0, hKw⟩), Finset.mem_univ _⟩ (fun q => x c (win oh ow q.1 q.2))
def maxPool2dBwd {C H W Ho Wo : ℕ} (argmax : Fin C → Fin Ho → Fin Wo → Fin H × Fin W)
    (g : Fin C → Fin Ho → Fin Wo → ℝ) (c : Fin C) (p : Fin H × Fin W) : ℝ :=
  ∑ oh : Fin Ho, ∑ ow : Fin Wo, if argmax c oh ow = p then g c oh ow else 0
noncomputable def avgPool2dFwd {P Ho Wo Kh Kw : ℕ}
    (win : Fin Ho → Fin Wo → Fin Kh → Fin Kw → Fin P) (x : Fin P → ℝ) (oh : Fin Ho) (ow : Fin Wo) : ℝ :=
  (∑ kh : Fin Kh, ∑ kw : Fin Kw, x (win oh ow kh kw)) / ((Kh * Kw : ℕ) : ℝ)
noncomputable def avgPool2dBwd {P Ho Wo Kh Kw : ℕ}
    (win : Fin Ho → Fin Wo → Fin Kh → Fin Kw → Fin P) (g : Fin Ho → Fin Wo → ℝ) (p : Fin P) : ℝ :=
  ∑ oh : Fin Ho, ∑ ow : Fin Wo, ∑ kh : Fin Kh, ∑ kw : Fin Kw, if win oh ow kh kw = p then g oh ow / ((Kh * Kw : ℕ) : ℝ) else 0
noncomputable def globalAvgPool2dFwd {C S : ℕ} (x : Fin C → Fin S → ℝ) (c : Fin C) : ℝ := (∑ p : Fin S, x c p) / (S : ℝ)
noncomputable def globalAvgPool2dBwd {C S : ℕ} (g : Fin C → ℝ) (c : Fin C) (_p : Fin S) : ℝ := g c / (S : ℝ)
def embeddingFwd {V H T : ℕ} (W : Fin V → Fin H → ℝ) (idx : Fin T → Fin V) (i : Fin T) (j : Fin H) : ℝ := W (idx i) j
def embeddingBwd {V H T : ℕ} (idx : Fin T → Fin V) (g : Fin T → Fin H → ℝ) (v : Fin V) (j : Fin H) : ℝ :=
  ∑ i : Fin T, if idx i = v then g i j else 0

lemma scatter_vjp {α β : Type*} [Fintype α] [Fintype β] [DecidableEq β] (f : α → β) (g : α → ℝ) (dx : β → ℝ) :
    ∑ b : β, (∑ a : α, if f a = b then g a else 0) * dx b = ∑ a : α, g a * dx (f a) := by
  simp_rw [Finset.sum_mul, ite_mul, zero_mul]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun a _ => by simp

lemma sup'_pert_eq {α : Type*} [Fintype α] (hne : (Finset.univ : Finset α).Nonempty) (f df : α → ℝ) (k0 : α) (t : ℝ)
    (h : ∀ k, k ≠ k0 → |t| * |df k - df k0| < f k0 - f k) :
    Finset.univ.sup' hne (fun k => f k + t * df k) = f k0 + t * df k0 := by
  refine le_antisymm (Finset.sup'_le hne _ fun k _ => ?_) (Finset.le_sup' (fun k => f k + t * df k) (Finset.mem_univ k0))
  by_cases hk : k = k0
  · subst hk; exact le_rfl
  · have h1 : t * (df k - df k0) ≤ |t| * |df k - df k0| := by rw [← abs_mul]; exact le_abs_self _
    linarith [h k hk]

lemma sup'_central_diff_vjp {α β κ : Type*} [Fintype α] [Fintype β] [Fintype κ] [DecidableEq β]
    (hne : (Finset.univ : Finset κ).Nonempty) (win : α → κ → β) (kmax : α → κ) (x dx : β → ℝ) (g : α → ℝ) (ε : ℝ) (hε : 0 < ε)
    (hstrict : ∀ a k, k ≠ kmax a → ε * |dx (win a k) - dx (win a (kmax a))| < x (win a (kmax a)) - x (win a k)) :
    (∑ a : α, g a * Finset.univ.sup' hne (fun k => x (win a k) + ε * dx (win a k)) -
     ∑ a : α, g a * Finset.univ.sup' hne (fun k => x (win a k) - ε * dx (win a k))) / (2 * ε) =
    ∑ b : β, (∑ a : α, if win a (kmax a) = b then g a else 0) * dx b := by
  have hε0 : ε ≠ 0 := ne_of_gt hε
  have hp : ∀ a, Finset.univ.sup' hne (fun k => x (win a k) + ε * dx (win a k)) = x (win a (kmax a)) + ε * dx (win a (kmax a)) :=
    fun a => sup'_pert_eq hne (fun k => x (win a k)) (fun k => dx (win a k)) (kmax a) ε
      (fun k hk => by simpa [abs_of_pos hε] using hstrict a k hk)
  have hm : ∀ a, Finset.univ.sup' hne (fun k => x (win a k) - ε * dx (win a k)) = x (win a (kmax a)) + (-ε) * dx (win a (kmax a)) :=
    fun a => by
      have := sup'_pert_eq hne (fun k => x (win a k)) (fun k => dx (win a k)) (kmax a) (-ε)
        (fun k hk => by simpa [abs_neg, abs_of_pos hε] using hstrict a k hk)
      simpa [sub_eq_add_neg, neg_mul] using this
  simp_rw [hp, hm, ← Finset.sum_sub_distrib, scatter_vjp]
  have hdiff : ∑ a : α, (g a * (x (win a (kmax a)) + ε * dx (win a (kmax a))) -
      g a * (x (win a (kmax a)) + -ε * dx (win a (kmax a)))) = (2 * ε) * ∑ a : α, g a * dx (win a (kmax a)) := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun a _ => by ring
  rw [hdiff]; field_simp [hε0]

/-- `PFEBG-INV-001`: Flatten forward/backward are exact inverse row-major reshapes and VJP adjoints. -/
theorem flatten_backward_vjp {B R C : ℕ} (g : Fin B → Fin (R * C) → ℝ) (dx : Fin B → Fin R → Fin C → ℝ) :
    (flattenBwd (flattenFwd dx) = dx ∧ flattenFwd (flattenBwd g) = g) ∧
    (∑ b : Fin B, ∑ r : Fin R, ∑ c : Fin C, flattenBwd g b r c * dx b r c =
     ∑ b : Fin B, ∑ k : Fin (R * C), g b k * flattenFwd dx b k) := by
  refine ⟨⟨by funext b r c; simp [flattenBwd, flattenFwd],
           by funext b k; exact congrArg (g b) (finProdFinEquiv.apply_symm_apply k)⟩, ?_⟩
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [← Fintype.sum_prod_type']; exact Fintype.sum_equiv finProdFinEquiv _ _ fun p => by simp [flattenBwd, flattenFwd]

/-- `PFEBG-INV-002`: MaxPool1d backward matches the exact central finite-difference VJP of windowed `maxPool1dFwd`. -/
theorem maxpool1d_backward_vjp {Lin Lout K : ℕ} (hK : 0 < K) (win : Fin Lout → Fin K → Fin Lin) (kmax : Fin Lout → Fin K)
    (x dx : Fin Lin → ℝ) (g : Fin Lout → ℝ) (ε : ℝ) (hε : 0 < ε)
    (hstrict : ∀ w k, k ≠ kmax w → ε * |dx (win w k) - dx (win w (kmax w))| < x (win w (kmax w)) - x (win w k)) :
    (∑ w : Fin Lout, g w * maxPool1dFwd hK win (fun i => x i + ε * dx i) w -
     ∑ w : Fin Lout, g w * maxPool1dFwd hK win (fun i => x i - ε * dx i) w) / (2 * ε) =
    ∑ i : Fin Lin, maxPool1dBwd (fun w => win w (kmax w)) g i * dx i := by
  exact sup'_central_diff_vjp ⟨⟨0, hK⟩, Finset.mem_univ _⟩ win kmax x dx g ε hε hstrict

/-- `PFEBG-INV-003`: MaxPool2d backward matches the exact central finite-difference VJP of windowed `maxPool2dFwd`. -/
theorem maxpool2d_backward_vjp {C H W Ho Wo Kh Kw : ℕ} (hKh : 0 < Kh) (hKw : 0 < Kw)
    (win : Fin Ho → Fin Wo → Fin Kh → Fin Kw → Fin H × Fin W) (kmax : Fin C → Fin Ho → Fin Wo → Fin Kh × Fin Kw)
    (x dx : Fin C → Fin H × Fin W → ℝ) (g : Fin C → Fin Ho → Fin Wo → ℝ) (ε : ℝ) (hε : 0 < ε)
    (hstrict : ∀ c oh ow q, q ≠ kmax c oh ow →
      ε * |dx c (win oh ow q.1 q.2) - dx c (win oh ow (kmax c oh ow).1 (kmax c oh ow).2)| <
      x c (win oh ow (kmax c oh ow).1 (kmax c oh ow).2) - x c (win oh ow q.1 q.2)) :
    (∑ c, ∑ oh, ∑ ow, g c oh ow * maxPool2dFwd hKh hKw win (fun c' p => x c' p + ε * dx c' p) c oh ow -
     ∑ c, ∑ oh, ∑ ow, g c oh ow * maxPool2dFwd hKh hKw win (fun c' p => x c' p - ε * dx c' p) c oh ow) / (2 * ε) =
    ∑ c, ∑ p, maxPool2dBwd (fun c' oh ow => win oh ow (kmax c' oh ow).1 (kmax c' oh ow).2) g c p * dx c p := by
  rw [← Finset.sum_sub_distrib, div_eq_mul_inv, Finset.sum_mul]; simp_rw [← div_eq_mul_inv]
  refine Finset.sum_congr rfl fun c _ => ?_
  simpa [maxPool2dFwd, maxPool2dBwd, Fintype.sum_prod_type] using
    sup'_central_diff_vjp ⟨(⟨0, hKh⟩, ⟨0, hKw⟩), Finset.mem_univ _⟩
      (fun (o : Fin Ho × Fin Wo) (q : Fin Kh × Fin Kw) => win o.1 o.2 q.1 q.2)
      (fun o => kmax c o.1 o.2) (x c) (dx c) (fun o => g c o.1 o.2) ε hε (fun o q hq => hstrict c o.1 o.2 q hq)

/-- `PFEBG-INV-004`: AvgPool2d backward distributes `grad_out / (kh * kw)` evenly (exact VJP). -/
theorem avgpool2d_backward_vjp {P Ho Wo Kh Kw : ℕ}
    (win : Fin Ho → Fin Wo → Fin Kh → Fin Kw → Fin P) (g : Fin Ho → Fin Wo → ℝ) (dx : Fin P → ℝ) :
    ∑ p : Fin P, avgPool2dBwd win g p * dx p = ∑ oh : Fin Ho, ∑ ow : Fin Wo, g oh ow * avgPool2dFwd win dx oh ow := by
  have hL : ∑ p : Fin P, avgPool2dBwd win g p * dx p =
      ∑ oh : Fin Ho, ∑ ow : Fin Wo, ∑ kh : Fin Kh, ∑ kw : Fin Kw, (g oh ow / ((Kh * Kw : ℕ) : ℝ)) * dx (win oh ow kh kw) := by
    simpa [avgPool2dBwd, Fintype.sum_prod_type] using
      scatter_vjp (fun q : (Fin Ho × Fin Wo) × (Fin Kh × Fin Kw) => win q.1.1 q.1.2 q.2.1 q.2.2)
        (fun q => g q.1.1 q.1.2 / ((Kh * Kw : ℕ) : ℝ)) dx
  rw [hL]; refine Finset.sum_congr rfl fun oh _ => Finset.sum_congr rfl fun ow _ => ?_
  unfold avgPool2dFwd; simp_rw [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun kh _ => Finset.sum_congr rfl fun kw _ => by ring

/-- `PFEBG-INV-005`: GlobalAvgPool2d backward distributes `grad_out[c] / (H * W)` (exact VJP + sum). -/
theorem globalavgpool2d_backward_vjp {C S : ℕ} (hS : 0 < S) (g : Fin C → ℝ) (dx : Fin C → Fin S → ℝ) (c : Fin C) :
    (∑ p : Fin S, globalAvgPool2dBwd g c p * dx c p = g c * globalAvgPool2dFwd dx c) ∧
    (∑ p : Fin S, globalAvgPool2dBwd g c p = g c) := by
  have hS0 : (S : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hS)
  refine ⟨by unfold globalAvgPool2dBwd globalAvgPool2dFwd; simp_rw [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]; exact Finset.sum_congr rfl fun p _ => by ring, ?_⟩
  unfold globalAvgPool2dBwd; simp [Finset.sum_const, nsmul_eq_mul]; field_simp [hS0]

/-- `PFEBG-INV-006`: Embedding backward scatter-adds by token id (exact VJP + zero on unused rows). -/
theorem pfebg_embedding_backward_scatter_add {V H T : ℕ} (idx : Fin T → Fin V) (g : Fin T → Fin H → ℝ) (dW : Fin V → Fin H → ℝ) :
    (∑ v : Fin V, ∑ j : Fin H, embeddingBwd idx g v j * dW v j = ∑ i : Fin T, ∑ j : Fin H, g i j * embeddingFwd dW idx i j) ∧
    (∀ v j, (∀ i, idx i ≠ v) → embeddingBwd idx g v j = 0) := by
  refine ⟨?_, fun v j hne => Finset.sum_eq_zero fun i _ => if_neg (hne i)⟩
  calc ∑ v, ∑ j, embeddingBwd idx g v j * dW v j = ∑ j, ∑ v, embeddingBwd idx g v j * dW v j := Finset.sum_comm
    _ = ∑ j, ∑ i, g i j * dW (idx i) j := Finset.sum_congr rfl fun j _ => scatter_vjp idx (fun i => g i j) (fun v => dW v j)
    _ = ∑ i, ∑ j, g i j * embeddingFwd dW idx i j := Finset.sum_comm

/-- `PFEBG-EQ-007`: Central finite-difference gradcheck on `embeddingFwd` equals exact `embeddingBwd` VJP,
    and repeated-token scatter-add strictly differs from overwrite when `g 0 j ≠ 0`. -/
theorem gradcheck_central_diff_and_additive_witness {V H T : ℕ}
    (W dW : Fin V → Fin H → ℝ) (idx : Fin T → Fin V) (g : Fin T → Fin H → ℝ)
    (v : Fin V) (j : Fin H) (g2 : Fin 2 → Fin H → ℝ) (hg0 : g2 0 j ≠ 0) (ε : ℝ) (hε : 0 < ε) :
    ((∑ i, ∑ k, g i k * embeddingFwd (fun v' k' => W v' k' + ε * dW v' k') idx i k -
      ∑ i, ∑ k, g i k * embeddingFwd (fun v' k' => W v' k' - ε * dW v' k') idx i k) / (2 * ε) =
     ∑ v', ∑ k, embeddingBwd idx g v' k * dW v' k) ∧
    embeddingBwd (fun _ : Fin 2 => v) g2 v j = g2 0 j + g2 1 j ∧ embeddingBwd (fun _ : Fin 2 => v) g2 v j ≠ g2 1 j := by
  have hε0 : ε ≠ 0 := ne_of_gt hε
  have hadd : embeddingBwd (fun _ : Fin 2 => v) g2 v j = g2 0 j + g2 1 j := by simp [embeddingBwd, Fin.sum_univ_two]
  refine ⟨?_, hadd, fun heq => hg0 (add_eq_right.mp (hadd ▸ heq))⟩
  rw [(pfebg_embedding_backward_scatter_add idx g dW).1]
  have hdiff : ∑ i : Fin T, ∑ k : Fin H, g i k * embeddingFwd (fun v' k' => W v' k' + ε * dW v' k') idx i k -
      ∑ i : Fin T, ∑ k : Fin H, g i k * embeddingFwd (fun v' k' => W v' k' - ε * dW v' k') idx i k =
      (2 * ε) * ∑ i : Fin T, ∑ k : Fin H, g i k * embeddingFwd dW idx i k := by
    simp_rw [← Finset.sum_sub_distrib, Finset.mul_sum, embeddingFwd]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  rw [hdiff]; field_simp [hε0]

end ProvableContracts.Theorems.Training.PoolFlattenEmbeddingGradflow
