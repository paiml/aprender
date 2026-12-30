import ProvableContracts.Defs.Sigmoid
import ProvableContracts.Theorems.Sigmoid.SiluZero
import ProvableContracts.Theorems.Sigmoid.SiluMonotone
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
# SwiGLU Kernel Contract Theorems (`swiglu-kernel-v1.yaml`)

Discharges `SG-INV-001`, `SG-EQ-006` (fused vs. unfused), `SG-EQ-007`
(8-lane SIMD vs. scalar), and the `swiglu` / `silu` contract equations
over `ℝ` with full affine projections `xW + b` and `xV + c`.

## Rust `model_of` Targets
- `aprender::nn::functional::{swiglu, swiglu_scalar}`
- `realizar::quantize::fused_swiglu_simd`
- `crates/aprender-contracts/src/kernels/swiglu.rs` (`swiglu_scalar`, `swiglu_avx2`)
-/

namespace ProvableContracts.Theorems.Compute.SwigluKernel

open ProvableContracts.Sigmoid Finset

/-- Full matrix-projected SwiGLU:
    `SwiGLU(x, W, V, b, c)_j = SiLU((x·W + b)_j) · (x·V + c)_j`. -/
noncomputable def swigluFull {d h : ℕ}
    (x : Fin d → ℝ) (W V : Fin d → Fin h → ℝ) (b c : Fin h → ℝ) (j : Fin h) : ℝ :=
  silu ((∑ i : Fin d, x i * W i j) + b j) * ((∑ i : Fin d, x i * V i j) + c j)

/-- Single-pass fused accumulator computing `(x·W)_j` and `(x·V)_j` together. -/
noncomputable def swigluFusedPass {d h : ℕ}
    (x : Fin d → ℝ) (W V : Fin d → Fin h → ℝ) (j : Fin h) : ℝ × ℝ :=
  ∑ i : Fin d, (x i * W i j, x i * V i j)

/-- Fused single-pass SwiGLU kernel over `ℝ`. -/
noncomputable def swigluFused {d h : ℕ}
    (x : Fin d → ℝ) (W V : Fin d → Fin h → ℝ) (b c : Fin h → ℝ) (j : Fin h) : ℝ :=
  let gv := swigluFusedPass x W V j
  silu (gv.1 + b j) * (gv.2 + c j)

/-- 8-lane chunked SIMD reduction with scalar tail over `Fin d`. -/
def simd8Sum {d : ℕ} (f : Fin d → ℝ) : ℝ :=
  (∑ q : Fin (d / 8), ∑ r : Fin 8, f ⟨8 * q.1 + r.1, by omega⟩) +
  (∑ t : Fin (d % 8), f ⟨8 * (d / 8) + t.1, by omega⟩)

/-- 8-lane SIMD SwiGLU kernel over `ℝ`. -/
noncomputable def swigluSimd8 {d h : ℕ}
    (x : Fin d → ℝ) (W V : Fin d → Fin h → ℝ) (b c : Fin h → ℝ) (j : Fin h) : ℝ :=
  silu (simd8Sum (fun i => x i * W i j) + b j) *
    (simd8Sum (fun i => x i * V i j) + c j)

/-- `SG-INV-001` & `equations.swiglu`: full matrix-projected zero preservation
    `SwiGLU(0, W, V, 0, 0) = 0` for arbitrary projection matrices `W, V`. -/
theorem swiglu_zero_preservation {d h : ℕ}
    (W V : Fin d → Fin h → ℝ) :
    swigluFull (0 : Fin d → ℝ) W V (0 : Fin h → ℝ) (0 : Fin h → ℝ) = 0 := by
  funext j
  simp [swigluFull, silu_zero]

/-- `equations.silu`: `SiLU(0) = 0` and `SiLU` is strictly monotone on `(0, ∞)`. -/
theorem swiglu_silu_zero_and_strictMono_pos :
    silu 0 = 0 ∧ ∀ {x y : ℝ}, 0 < x → x < y → silu x < silu y :=
  ⟨silu_zero, fun hx hxy => silu_strictMono_pos hx hxy⟩

/-- `SG-EQ-006` (`FALSIFY-SG-002`): algebraic equivalence of single-pass fused SwiGLU
    and two-pass unfused SwiGLU over `ℝ`. -/
theorem swiglu_fused_eq_unfused {d h : ℕ}
    (x : Fin d → ℝ) (W V : Fin d → Fin h → ℝ) (b c : Fin h → ℝ) :
    swigluFused x W V b c = swigluFull x W V b c := by
  funext j
  simp [swigluFused, swigluFusedPass, swigluFull, Prod.fst_sum, Prod.snd_sum]

/-- Exact 8-lane chunk + tail partition equals scalar reduction over `Fin d`. -/
theorem simd8Sum_eq_sum {d : ℕ} (f : Fin d → ℝ) :
    simd8Sum f = ∑ i : Fin d, f i := by
  unfold simd8Sum
  rw [← Finset.sum_filter_add_sum_filter_not (s := Finset.univ)
    (p := fun i : Fin d => i.1 < 8 * (d / 8))]
  congr 1
  · rw [← Fintype.sum_prod_type']
    refine Finset.sum_bij (fun p _ => (⟨8 * p.1.1 + p.2.1, by omega⟩ : Fin d)) ?_ ?_ ?_ ?_
    · intro p _
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      omega
    · intro p₁ _ p₂ _ h
      have hval : 8 * p₁.1.1 + p₁.2.1 = 8 * p₂.1.1 + p₂.2.1 := congrArg Fin.val h
      exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))
    · intro i hi
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
      exact ⟨(⟨i.1 / 8, by omega⟩, ⟨i.1 % 8, by omega⟩), Finset.mem_univ _,
        Fin.ext (by dsimp; omega)⟩
    · intro _ _; rfl
  · refine Finset.sum_bij (fun t _ => (⟨8 * (d / 8) + t.1, by omega⟩ : Fin d)) ?_ ?_ ?_ ?_
    · intro t _
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      omega
    · intro t₁ _ t₂ _ h
      have hval : 8 * (d / 8) + t₁.1 = 8 * (d / 8) + t₂.1 := congrArg Fin.val h
      exact Fin.ext (by omega)
    · intro i hi
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
      exact ⟨⟨i.1 - 8 * (d / 8), by omega⟩, Finset.mem_univ _, Fin.ext (by dsimp; omega)⟩
    · intro _ _; rfl

/-- `SG-EQ-007` (`FALSIFY-SG-004`): algebraic equivalence of 8-lane chunked SIMD
    SwiGLU (with scalar tail) and scalar SwiGLU over `ℝ`. -/
theorem swiglu_simd8_eq_scalar {d h : ℕ}
    (x : Fin d → ℝ) (W V : Fin d → Fin h → ℝ) (b c : Fin h → ℝ) :
    swigluSimd8 x W V b c = swigluFull x W V b c := by
  funext j
  simp [swigluSimd8, swigluFull, simd8Sum_eq_sum]

end ProvableContracts.Theorems.Compute.SwigluKernel
