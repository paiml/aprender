import ProvableContracts.Theorems.Sampling.SeededDraw
import ProvableContracts.Theorems.Sampling.SimdArgmax

/-!
# APR Sampler Neutral-Parameter & Temperature Equivalence (`sampling-algorithms-v1` / `SA-EQ-004`, `SA-EQ-009`)

Models `realizar::sampling::{is_greedy, draw}` (`crates/aprender-serve/src/sampling.rs`) and
`apr_transformer::generation::sample_from_logits`
(`crates/aprender-serve/src/apr_transformer/generation.rs:38-43`).

Provides a single unified dispatch function `aprSample` matching `sample_from_logits`:
- When `isGreedy T k` (`T = 0 ∨ k = 1`), dispatches to `argmaxLast logits` (last-maximum
  tie-breaking, matching `argmax_logits` / `Iterator::max_by`).
- Otherwise (`T ≠ 0 ∧ k ≠ 1`), draws via `SeededDraw.draw T k p r sorted`.

## Not Proved
- IEEE-754 `f32` rounding, NaN logits, and `exp` overflow (proved over exact `ℝ`; NaN dropping
  and tiny-temperature scaling are proved in `NanDropped.lean` and `TinyTemperature.lean`).
- Sorting `logits` into `sorted` (proved in `TopKSelect.lean`).
-/

namespace ProvableContracts.Theorems.Sampling.AprSampleEquiv

open ProvableContracts.Sampling
open ProvableContracts.Sampling.SeededDraw
open ProvableContracts.Theorems.Sampling.SimdArgmax

/-- Greedy dispatch predicate matching `realizar::sampling::is_greedy`:
    `temperature == 0.0 || top_k == 1`. -/
noncomputable def isGreedy (T : ℝ) (k : ℕ) : Bool :=
  decide (T = 0) || decide (k = 1)

/-- Unified APR sampler dispatch matching `apr_transformer::generation::sample_from_logits`:
    greedy (`argmaxLast logits`) when `isGreedy T k`, else `SeededDraw.draw T k p r sorted`. -/
noncomputable def aprSample (T p r : ℝ) (k : ℕ) (logits : List ℝ) (sorted : Tokens) : ℕ :=
  if isGreedy T k then argmaxLast logits else SeededDraw.draw T k p r sorted

/-- **SA-EQ-004** (`temperature_scaling`): At unit temperature `T = 1`, `SeededDraw.probs 1 xs`
    is identically the unscaled softmax distribution over `xs`. -/
theorem sa_temperature_identity (xs : Tokens) :
    SeededDraw.probs 1 xs =
      xs.map (fun x => (x.1, Real.exp x.2 / (xs.map (fun y => Real.exp y.2)).sum)) := by
  unfold SeededDraw.probs
  simp only [div_one]

/-- **SA-EQ-009** (APR-path neutral parameters & `T = 0` greedy equivalence):
    1. Under non-greedy neutral parameters (`T > 0`, `k = 0 ∨ (k ≠ 1 ∧ sorted.length ≤ k)`,
       `p ≥ 1`), `SeededDraw.kept` retains all tokens `sorted` and `aprSample T p r k logits sorted`
       equals temperature-only `aprSample T 1 r 0 logits sorted` (`SeededDraw.draw T 0 1 r sorted`).
    2. At `T = 0`, `aprSample 0 p r k logits sorted` dispatches to `argmaxLast logits`, which for
       any non-empty `logits` returns an in-bounds global maximum (last maximum on ties). -/
theorem sa_apr_neutral_params_equiv (T p r : ℝ) (k : ℕ) (logits : List ℝ) (sorted : Tokens)
    (hT : 0 < T) (hk : k = 0 ∨ (k ≠ 1 ∧ sorted.length ≤ k)) (hp : 1 ≤ p) (hl : logits ≠ []) :
    SeededDraw.kept T k p sorted = sorted ∧
    aprSample T p r k logits sorted = aprSample T 1 r 0 logits sorted ∧
    aprSample 0 p r k logits sorted = argmaxLast logits ∧
    (∃ h : argmaxLast logits < logits.length,
      (∀ j (hj : j < logits.length), logits[j] ≤ logits[argmaxLast logits]) ∧
      (∀ j (hj : j < logits.length), logits[j] = logits[argmaxLast logits] →
        j ≤ argmaxLast logits)) := by
  have hTne : T ≠ 0 := ne_of_gt hT
  have hk_ne1 : k ≠ 1 := by
    rcases hk with rfl | ⟨hne, _⟩
    · omega
    · exact hne
  have hng_k : isGreedy T k = false := by
    simp [isGreedy, hTne, hk_ne1]
  have hng_0 : isGreedy T 0 = false := by
    simp [isGreedy, hTne]
  have hg_0 : isGreedy 0 k = true := by
    simp [isGreedy]
  have hkept : SeededDraw.kept T k p sorted = sorted := by
    rw [SeededDraw.top_k_alone (Or.inr hp)]
    rcases hk with rfl | ⟨_, hle⟩
    · simp
    · split_ifs
      · rfl
      · exact List.take_of_length_le hle
  have hkept0 : SeededDraw.kept T 0 1 sorted = sorted := by
    rw [SeededDraw.top_k_alone (Or.inr le_rfl)]
    simp
  have hdraw : aprSample T p r k logits sorted = aprSample T 1 r 0 logits sorted := by
    unfold aprSample
    rw [hng_k, hng_0]
    simp only [Bool.false_eq_true, ↓reduceIte]
    unfold SeededDraw.draw
    rw [hkept, hkept0]
  have hgreedy : aprSample 0 p r k logits sorted = argmaxLast logits := by
    unfold aprSample
    rw [hg_0]
    simp
  exact ⟨hkept, hdraw, hgreedy, argmaxLast_is_last_max hl⟩

end ProvableContracts.Theorems.Sampling.AprSampleEquiv
