import ProvableContracts.Theorems.Sampling.RepeatPenalty
import ProvableContracts.Theorems.Sampling.SimdArgmax

/-!
# Vector Repeat-Penalty Theorems (`sampling-algorithms-v1` / `SA-EQ-006`, `SA-BND-007`)

Models `OwnedQuantizedModel::apply_repeat_penalty`
(`crates/aprender-serve/src/gguf/inference/generate_quantized.rs:167`) over a logit list and
the trailing `last_n` window of recent token IDs, delegating scalar logit scaling to
`ProvableContracts.Sampling.applyPenalty` and argmax selection to `SimdArgmax.argmaxLast`.

## Not Proved
- IEEE-754 `f32` rounding and NaN logits (proved over exact `ℝ`).
- Runtime mutation / in-place slice aliasing (modeled functionally via `List.mapIdx`).
-/

namespace ProvableContracts.Theorems.Sampling.RepeatPenaltyVec

open ProvableContracts.Sampling
open ProvableContracts.Theorems.Sampling.SimdArgmax

/-- Trailing window of the last `lastN` token IDs from `recent`. -/
def lastNWindow (recent : List ℕ) (lastN : ℕ) : List ℕ :=
  recent.drop (recent.length - lastN)

/-- List-level repeat penalty over `lastNWindow recent lastN`, applying
    `ProvableContracts.Sampling.applyPenalty` to each token in the trailing window. -/
noncomputable def applyRepeatPenaltyList (logits : List ℝ) (recent : List ℕ)
    (ρ : ℝ) (lastN : ℕ) : List ℝ :=
  logits.mapIdx (fun tok v => if tok ∈ lastNWindow recent lastN then applyPenalty v ρ else v)

/-- **SA-EQ-006** (`repeat_penalty` identity at `ρ = 1`): Applying repeat penalty with `ρ = 1`
    over any `recent` history and window `lastN` leaves the entire logit list unchanged. -/
theorem sa_repeat_penalty_unity_identity (logits : List ℝ) (recent : List ℕ) (lastN : ℕ) :
    applyRepeatPenaltyList logits recent 1 lastN = logits := by
  unfold applyRepeatPenaltyList
  apply List.ext_getElem
  · simp
  · intro i hi1 hi2
    simp only [List.getElem_mapIdx]
    split_ifs
    · exact penalty_one_identity logits[i]
    · rfl

/-- **SA-BND-007** (`repeat_penalty` demotes repeated token): If token `tokT` is in the
    `lastN` window with positive logit `logits[tokT] > 0`, penalty `ρ ≥ 1`, and an unpenalized
    competitor `tokU` satisfies `logits[tokT] / ρ < logits[tokU]`, then `argmaxLast` of the
    penalized logit list is strictly not `tokT`. -/
theorem sa_repeat_penalty_demotes_repeated_token (logits : List ℝ) (recent : List ℕ)
    (ρ : ℝ) (lastN tokT tokU : ℕ)
    (hT_lt : tokT < logits.length)
    (hU_lt : tokU < logits.length)
    (hT_mem : tokT ∈ lastNWindow recent lastN)
    (hU_nmem : tokU ∉ lastNWindow recent lastN)
    (hpos : 0 < logits[tokT])
    (hρ : 1 ≤ ρ)
    (hlt : logits[tokT] / ρ < logits[tokU]) :
    argmaxLast (applyRepeatPenaltyList logits recent ρ lastN) ≠ tokT := by
  have _hred : applyPenalty logits[tokT] ρ ≤ logits[tokT] :=
    penalty_reduces_positive logits[tokT] ρ hpos hρ
  set pen := applyRepeatPenaltyList logits recent ρ lastN
  have hlen : pen.length = logits.length := by simp [pen, applyRepeatPenaltyList]
  have hne : pen ≠ [] := by
    intro hnil
    have : pen.length = 0 := by simp [hnil]
    omega
  obtain ⟨harg_lt, hmax, _⟩ := argmaxLast_is_last_max hne
  intro heq
  have hle := hmax tokU (hlen ▸ hU_lt)
  have hpen_U : pen[tokU]'(hlen ▸ hU_lt) = logits[tokU] := by
    simp [pen, applyRepeatPenaltyList, hU_nmem]
  have hpen_T : pen[tokT]'(hlen ▸ hT_lt) = logits[tokT] / ρ := by
    simp [pen, applyRepeatPenaltyList, hT_mem, applyPenalty, hpos]
  have harg_val : pen[argmaxLast pen]'harg_lt = pen[tokT]'(hlen ▸ hT_lt) := by
    congr 1
  rw [hpen_U, harg_val, hpen_T] at hle
  linarith

end ProvableContracts.Theorems.Sampling.RepeatPenaltyVec
