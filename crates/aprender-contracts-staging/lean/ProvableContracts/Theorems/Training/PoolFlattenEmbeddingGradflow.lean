import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Pooling, Flatten, and Embedding Backward Gradient Flow
Contract: `contracts/pool-flatten-embedding-backward-gradflow-v1.yaml` (`PFEBG-INV-001`..`PFEBG-EQ-007`).
Models `FlattenBackward`, `MaxPool1dBackward`, `MaxPool2dBackward`, `AvgPool2dBackward`,
`GlobalAvgPool2dBackward`, and `EmbeddingBackward` in `crates/aprender-core/src/autograd/grad_fn.rs`,
proving exact VJP adjoint identities `⟨gradOut, J(dx)⟩ = ⟨backward(gradOut), dx⟩` over `ℝ`
and algebraic mutation-separation witnesses.
-/
namespace ProvableContracts.Theorems.Training.PoolFlattenEmbeddingGradflow
open Finset
noncomputable section

def flattenForward {ι κ : Type*} (e : ι ≃ κ) (x : ι → ℝ) (k : κ) : ℝ := x (e.symm k)
def flattenBackward {ι κ : Type*} (e : ι ≃ κ) (gradOut : κ → ℝ) (i : ι) : ℝ := gradOut (e i)
def maxPool1dBackward {W L : ℕ} (argmax : Fin W → Fin L) (gradOut : Fin W → ℝ) (j : Fin L) : ℝ :=
  ∑ w : Fin W, if argmax w = j then gradOut w else 0
def maxPool2dBackward {C W P : ℕ} (argmax : Fin C → Fin W → Fin P)
    (gradOut : Fin C → Fin W → ℝ) (c : Fin C) (p : Fin P) : ℝ :=
  ∑ w : Fin W, if argmax c w = p then gradOut c w else 0
def avgPool2dForward {W P : ℕ} (inWindow : Fin W → Fin P → Bool) (area : ℝ)
    (dx : Fin P → ℝ) (w : Fin W) : ℝ :=
  (1 / area) * ∑ p : Fin P, if inWindow w p then dx p else 0
def avgPool2dBackward {W P : ℕ} (inWindow : Fin W → Fin P → Bool) (area : ℝ)
    (gradOut : Fin W → ℝ) (p : Fin P) : ℝ :=
  ∑ w : Fin W, if inWindow w p then gradOut w / area else 0
def globalAvgPool2dForward {P : ℕ} (area : ℝ) (dx : Fin P → ℝ) : ℝ :=
  (1 / area) * ∑ p : Fin P, dx p
def globalAvgPool2dBackward {P : ℕ} (area : ℝ) (gradOut : ℝ) (_ : Fin P) : ℝ := gradOut / area
def embeddingBackward {S V : ℕ} (idx : Fin S → Fin V) (gradOut : Fin S → ℝ) (r : Fin V) : ℝ :=
  ∑ i : Fin S, if idx i = r then gradOut i else 0
def embeddingOverwrite {S V : ℕ} (idx : Fin S → Fin V) (gradOut : Fin S → ℝ) (r : Fin V) : ℝ :=
  (List.finRange S).foldl (fun acc i => if idx i = r then gradOut i else acc) 0
def zeroBackward {n : ℕ} (_ : Fin n → ℝ) (_ : Fin n) : ℝ := 0

theorem scatterAdd_adjoint {α β : Type*} [Fintype α] [Fintype β] [DecidableEq β]
    (idx : α → β) (gradOut : α → ℝ) (dx : β → ℝ) :
    ∑ a : α, gradOut a * dx (idx a) =
    ∑ b : β, (∑ a : α, if idx a = b then gradOut a else 0) * dx b := by
  trans (∑ b : β, ∑ a : α, (if idx a = b then gradOut a else 0) * dx b)
  · rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun a _ => by simp [ite_mul, zero_mul]
  · exact Finset.sum_congr rfl fun b _ => (Finset.sum_mul _ _ _).symm

/-- PFEBG-INV-001: Flatten/reshape bijection preserves element count and inner product. -/
theorem flatten_backward_gradflow {ι κ : Type*} [Fintype ι] [Fintype κ]
    (e : ι ≃ κ) (gradOut : κ → ℝ) (dx : ι → ℝ) :
    Fintype.card κ = Fintype.card ι ∧
    ∑ k : κ, gradOut k * flattenForward e dx k =
    ∑ i : ι, flattenBackward e gradOut i * dx i :=
  ⟨(Fintype.card_congr e).symm,
    (Fintype.sum_equiv e _ _ fun i => by simp [flattenForward, flattenBackward]).symm⟩

/-- PFEBG-INV-002: MaxPool1d argmax scatter-add VJP adjoint, conservation, and zero off-argmax. -/
theorem maxpool1d_backward_gradflow {W L : ℕ} (argmax : Fin W → Fin L)
    (gradOut : Fin W → ℝ) (dx : Fin L → ℝ) :
    (∑ w : Fin W, gradOut w * dx (argmax w) =
      ∑ j : Fin L, maxPool1dBackward argmax gradOut j * dx j) ∧
    (∑ j : Fin L, maxPool1dBackward argmax gradOut j = ∑ w : Fin W, gradOut w) ∧
    (∀ j : Fin L, (∀ w : Fin W, argmax w ≠ j) → maxPool1dBackward argmax gradOut j = 0) :=
  ⟨scatterAdd_adjoint argmax gradOut dx,
    by simpa [maxPool1dBackward] using (scatterAdd_adjoint argmax gradOut (fun _ => (1 : ℝ))).symm,
    fun j hj => Finset.sum_eq_zero fun w _ => if_neg (hj w)⟩

/-- PFEBG-INV-003: MaxPool2d per-channel 2D window argmax scatter-add VJP adjoint. -/
theorem maxpool2d_backward_gradflow {C W P : ℕ} (argmax : Fin C → Fin W → Fin P)
    (gradOut : Fin C → Fin W → ℝ) (dx : Fin C → Fin P → ℝ) :
    (∑ c : Fin C, ∑ w : Fin W, gradOut c w * dx c (argmax c w)) =
    (∑ c : Fin C, ∑ p : Fin P, maxPool2dBackward argmax gradOut c p * dx c p) :=
  Finset.sum_congr rfl fun c _ => scatterAdd_adjoint (argmax c) (gradOut c) (dx c)

/-- PFEBG-INV-004: AvgPool2d distributes `gradOut(w) / area` evenly over each window. -/
theorem avgpool2d_backward_gradflow {W P : ℕ} (inWindow : Fin W → Fin P → Bool)
    (area : ℝ) (gradOut : Fin W → ℝ) (dx : Fin P → ℝ) :
    ∑ w : Fin W, gradOut w * avgPool2dForward inWindow area dx w =
    ∑ p : Fin P, avgPool2dBackward inWindow area gradOut p * dx p := by
  simp only [avgPool2dForward, avgPool2dBackward, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun w _ => ?_
  by_cases h : inWindow w p = true
  · simp [h]; ring
  · simp [h]

/-- PFEBG-INV-005: GlobalAvgPool2d distributes `gradOut / (H * W)` across each spatial plane. -/
theorem globalavgpool2d_backward_gradflow {P : ℕ} (hP : P ≠ 0) (gradOut : ℝ) (dx : Fin P → ℝ) :
    (gradOut * globalAvgPool2dForward (P : ℝ) dx =
      ∑ p : Fin P, globalAvgPool2dBackward (P : ℝ) gradOut p * dx p) ∧
    (∑ p : Fin P, globalAvgPool2dBackward (P : ℝ) gradOut p = gradOut) := by
  refine ⟨?_, ?_⟩
  · simp only [globalAvgPool2dForward, globalAvgPool2dBackward, Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by ring
  · simp only [globalAvgPool2dBackward, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_div_cancel₀ gradOut (Nat.cast_ne_zero.mpr hP)

/-- PFEBG-INV-006: Embedding scatter-add VJP adjoint, additive accumulation, and zero unused rows. -/
theorem gradflow_embedding_backward {S V : ℕ} (idx : Fin S → Fin V)
    (gradOut : Fin S → ℝ) (dW : Fin V → ℝ) :
    (∑ i : Fin S, gradOut i * dW (idx i) =
      ∑ r : Fin V, embeddingBackward idx gradOut r * dW r) ∧
    (∀ r : Fin V, (∀ i : Fin S, idx i ≠ r) → embeddingBackward idx gradOut r = 0) ∧
    (∀ (r : Fin V) (i₁ i₂ : Fin S), i₁ ≠ i₂ → idx i₁ = r → idx i₂ = r →
      (∀ i : Fin S, idx i = r → i = i₁ ∨ i = i₂) →
      embeddingBackward idx gradOut r = gradOut i₁ + gradOut i₂) := by
  refine ⟨scatterAdd_adjoint idx gradOut dW, fun r hr => Finset.sum_eq_zero fun i _ => if_neg (hr i),
    fun r i₁ i₂ hne h1 h2 hall => ?_⟩
  unfold embeddingBackward
  rw [← Finset.sum_filter]
  have hfilt : Finset.univ.filter (fun i : Fin S => idx i = r) = {i₁, i₂} := by
    ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Finset.mem_singleton]
    exact ⟨hall i, fun h => h.elim (fun e => e ▸ h1) (fun e => e ▸ h2)⟩
  rw [hfilt, Finset.sum_pair hne]

/-- PFEBG-EQ-007: Concrete algebraic mutation-separation witnesses for AvgPool2d, MaxPool2d, Flatten, Embedding. -/
theorem mutation_separation_witnesses (grad : ℝ) (hg : grad ≠ 0) :
    avgPool2dBackward (fun (_ : Fin 1) (_ : Fin 2) => true) 2 (fun _ => grad) 0 ≠ grad * 2 ∧
    maxPool2dBackward (fun (_ : Fin 1) (_ : Fin 1) => (1 : Fin 2)) (fun _ _ => grad) 0 0 ≠
      maxPool2dBackward (fun (_ : Fin 1) (_ : Fin 1) => (0 : Fin 2)) (fun _ _ => grad) 0 0 ∧
    zeroBackward (fun _ : Fin 1 => (1 : ℝ)) 0 ≠
      flattenBackward (Equiv.refl (Fin 1)) (fun _ : Fin 1 => (1 : ℝ)) 0 ∧
    embeddingOverwrite (fun _ : Fin 2 => (0 : Fin 1)) (fun _ => (1 : ℝ)) 0 ≠
      embeddingBackward (fun _ : Fin 2 => (0 : Fin 1)) (fun _ => (1 : ℝ)) 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [avgPool2dBackward, Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton, ↓reduceIte]
    intro h; apply hg; linarith
  · simp only [maxPool2dBackward, Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton]
    have h01 : (1 : Fin 2) ≠ (0 : Fin 2) := by decide
    simp only [h01, ↓reduceIte]; exact hg.symm
  · simp only [zeroBackward, flattenBackward]; norm_num
  · have hfr : List.finRange 2 = [0, 1] := by decide
    simp only [embeddingOverwrite, embeddingBackward, hfr, List.foldl_cons, List.foldl_nil,
      ↓reduceIte, Fin.sum_univ_two]; norm_num

end
end ProvableContracts.Theorems.Training.PoolFlattenEmbeddingGradflow
