import ProvableContracts.Theorems.Rope.ScaledFrequencies

/-!
# YaRN keeps the original base

The model is `ScaledFrequencies`: `ScaledRoPE::compute_frequencies` of
`crates/aprender-serve/src/layers/scaled_rope.rs` over the reals.
-/

namespace ProvableContracts.Rope.YarnOriginalBase

open Real ScaledFrequencies

-- Status: proved
/-- **The scaled base of YaRN is the base**, for all lengths and factors. -/
theorem yarn_base_is_original (dim : ℕ) (B o t fast slow : ℝ) :
    scaledBase dim B (.yarn o t fast slow) = B := rfl

-- Status: proved
/-- **Only the NTK scalings change the base.** The others keep it. NTK with a positive scale multiplies
it by `scale ^ (dim / (dim - 2))`, which leaves it alone for scale 1 only. -/
theorem only_ntk_changes_the_base (dim : ℕ) (hd : 2 < dim) (B : ℝ) (hB : 0 < B) :
    (∀ sc : Scaling, ¬sc.isNtk → scaledBase dim B sc = B) ∧
    (∀ s, 0 < s → scaledBase dim B (.ntk s) = B * s ^ ((dim : ℝ) / ((dim : ℝ) - 2)) ∧
      (scaledBase dim B (.ntk s) = B ↔ s = 1)) ∧
    ∀ o t, scaledBase dim B (.dynamicNtk o t) = scaledBase dim B (.ntk (t / o)) := by
  have hd' : (2 : ℝ) < dim := by exact_mod_cast hd
  have he : (dim : ℝ) / ((dim : ℝ) - 2) ≠ 0 := (div_pos (by linarith) (by linarith)).ne'
  refine ⟨fun sc h => ?_, fun s hs => ⟨rfl, ?_⟩, fun _ _ => rfl⟩
  · cases sc <;> first | rfl | exact absurd trivial h
  · change B * s ^ _ = B ↔ _
    rw [mul_eq_left₀ hB.ne']
    constructor
    · intro h
      exact (rpow_left_inj hs.le zero_le_one he).mp (h.trans (one_rpow _).symm)
    · rintro rfl; exact one_rpow _

-- Status: proved
/-- **YaRN frequencies come from the original base.** They are `B ^ (-2 i / dim)`. The NTK base gives
another frequency for every pair but the first, unless the two lengths are equal: then both agree. -/
theorem yarn_frequencies_from_original_base (dim : ℕ) (hd : 2 < dim) (B o t fast slow : ℝ)
    (hB : 0 < B) (ho : 0 < o) (ht : 0 < t) (i : ℕ) :
    invFreq dim (scaledBase dim B (.yarn o t fast slow)) i = B ^ (-2 * (i : ℝ) / (dim : ℝ)) ∧
      (0 < i → (invFreq dim (scaledBase dim B (.yarn o t fast slow)) i ≠
        invFreq dim (ntkBase dim B (t / o)) i ↔ t ≠ o)) := by
  refine ⟨rfl, fun hi => not_congr ?_⟩
  have hd' : (0 : ℝ) < dim := by exact_mod_cast (by omega : 0 < dim)
  have hi' : (0 : ℝ) < i := by exact_mod_cast hi
  have hne : -2 * (i : ℝ) / (dim : ℝ) ≠ 0 := (div_neg_of_neg_of_pos (by linarith) hd').ne
  have hs : 0 < t / o := div_pos ht ho
  have hN : 0 < ntkBase dim B (t / o) := mul_pos hB (rpow_pos_of_pos hs _)
  change B ^ _ = ntkBase dim B (t / o) ^ _ ↔ _
  rw [rpow_left_inj hB.le hN.le hne, eq_comm]
  exact ((only_ntk_changes_the_base dim hd B hB).2.1 _ hs).2.trans (div_eq_one_iff_eq ho.ne')

end ProvableContracts.Rope.YarnOriginalBase
