import ProvableContracts.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

/-!
# Definitions and Helper Lemmas for Model Pruning and Merging

Real-number (`ℝ`) and exact-integer (`ℕ`/`Fin`/`Finset`/`List`) models of the pruning and
merging code in `aprender-core` and `apr-cli`.
-/

namespace ProvableContracts.Models

open Finset
open scoped Classical

/-- Two-element function `Fin 2 → α`, for concrete examples and counterexamples. -/
def pair2 {α : Type*} (a b : α) : Fin 2 → α := fun i => if i.val = 0 then a else b
abbrev vec2 (a b : ℝ) : Fin 2 → ℝ := pair2 a b

lemma pair2_zero {α : Type*} (a b : α) : pair2 a b 0 = a := rfl
lemma pair2_one {α : Type*} (a b : α) : pair2 a b 1 = b := rfl

lemma fin2_forall {P : Fin 2 → Prop} (h0 : P 0) (h1 : P 1) : ∀ i : Fin 2, P i := by
  intro ⟨n, hn⟩
  match n, hn with
  | 0, _ => exact h0
  | 1, _ => exact h1
  | _ + 2, hn => omega

/-! ## 1–2. Weighted merge and SLERP definitions and lemmas -/

/-- Normalized weights `w_m / Σ_j w_j` (`merge.rs:calculate_merge_weights`, over `ℝ`). -/
noncomputable def normWeights {k : ℕ} (w : Fin k → ℝ) : Fin k → ℝ :=
  fun m => w m / ∑ j : Fin k, w j

/-- Weighted sum `Σ_m models_m[i] * w_m` (`merge.rs:merge_tensors`, over `ℝ`). -/
noncomputable def weightedMerge {k d : ℕ} (w : Fin k → ℝ) (models : Fin k → Fin d → ℝ) :
    Fin d → ℝ :=
  fun i => ∑ m : Fin k, models m i * w m

def vecDot {d : ℕ} (a b : Fin d → ℝ) : ℝ := ∑ i : Fin d, a i * b i
def vecNormSq {d : ℕ} (v : Fin d → ℝ) : ℝ := ∑ i : Fin d, v i * v i
noncomputable def vecNorm {d : ℕ} (v : Fin d → ℝ) : ℝ := Real.sqrt (vecNormSq v)
def lerpVec {d : ℕ} (a b : Fin d → ℝ) (t : ℝ) : Fin d → ℝ := fun i => a i * (1 - t) + b i * t
def clampUnit (x : ℝ) : ℝ := max (-1) (min 1 x)
noncomputable def slerpT (a b : ℝ) : ℝ := b / (a + b)
def slerpTSingle (w : ℝ) : ℝ := 1 - w
def slerpTOld (w : Fin 2 → ℝ) : ℝ := w 0

/-- Exact real model of `merge.rs:slerp_vectors` (same `1e-12` and `1e-6` guards and clamp). -/
noncomputable def slerpVec {d : ℕ} (a b : Fin d → ℝ) (t : ℝ) : Fin d → ℝ :=
  let na := vecNorm a
  let nb := vecNorm b
  if na < (1 : ℝ) / 10 ^ 12 ∨ nb < (1 : ℝ) / 10 ^ 12 then lerpVec a b t
  else
    let ω := Real.arccos (clampUnit (vecDot a b / (na * nb)))
    if |ω| < (1 : ℝ) / 10 ^ 6 then lerpVec a b t
    else
      fun i =>
        (Real.sin ((1 - t) * ω) / Real.sin ω) * a i +
        (Real.sin (t * ω) / Real.sin ω) * b i

lemma vecNorm_e0 : vecNorm (vec2 1 0) = 1 := by
  simp only [vecNorm, vecNormSq, Fin.sum_univ_two, pair2_zero, pair2_one]; norm_num

lemma vecNorm_e1 : vecNorm (vec2 0 1) = 1 := by
  simp only [vecNorm, vecNormSq, Fin.sum_univ_two, pair2_zero, pair2_one]; norm_num

lemma vecDot_e0_e1 : vecDot (vec2 1 0) (vec2 0 1) = 0 := by
  simp only [vecDot, Fin.sum_univ_two, pair2_zero, pair2_one]; norm_num

lemma vecNormSq_nonneg {d : ℕ} (v : Fin d → ℝ) : 0 ≤ vecNormSq v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

lemma vecNorm_sq {d : ℕ} (v : Fin d → ℝ) : vecNorm v ^ 2 = vecNormSq v :=
  Real.sq_sqrt (vecNormSq_nonneg v)

lemma vecNormSq_linear_comb {d : ℕ} (a b : Fin d → ℝ) (ca cb : ℝ) :
    vecNormSq (fun i => ca * a i + cb * b i) =
      ca ^ 2 * vecNormSq a + 2 * ca * cb * vecDot a b + cb ^ 2 * vecNormSq b := by
  unfold vecNormSq vecDot
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

lemma vecDot_unit_bounds {d : ℕ} (a b : Fin d → ℝ)
    (hna : vecNorm a = 1) (hnb : vecNorm b = 1) : -1 ≤ vecDot a b ∧ vecDot a b ≤ 1 := by
  have ha : vecNormSq a = 1 := by rw [← vecNorm_sq, hna]; norm_num
  have hb : vecNormSq b = 1 := by rw [← vecNorm_sq, hnb]; norm_num
  have h1 := vecNormSq_nonneg (fun i => (1 : ℝ) * a i + (-1) * b i)
  have h2 := vecNormSq_nonneg (fun i => (1 : ℝ) * a i + 1 * b i)
  rw [vecNormSq_linear_comb, ha, hb] at h1 h2
  exact ⟨by linarith, by linarith⟩

lemma clampUnit_eq_self {x : ℝ} (h1 : -1 ≤ x) (h2 : x ≤ 1) : clampUnit x = x := by
  unfold clampUnit; rw [min_eq_right h2, max_eq_right h1]

lemma clampUnit_gt_neg_one {x : ℝ} (hx : -1 < x) : -1 < clampUnit x ∧ clampUnit x ≤ 1 := by
  unfold clampUnit
  have hmin : -1 < min 1 x := lt_min (by norm_num) hx
  rw [max_eq_right (le_of_lt hmin)]
  exact ⟨hmin, min_le_left 1 x⟩

lemma slerp_sin_pos {c : ℝ} (hgt : -1 < c) (hle1 : c ≤ 1)
    (hge : (1 : ℝ) / 10 ^ 6 ≤ |Real.arccos c|) : 0 < Real.sin (Real.arccos c) := by
  rw [abs_of_nonneg (Real.arccos_nonneg c)] at hge
  have hne : Real.arccos c ≠ Real.pi := by
    intro heq
    have hcos := Real.cos_arccos (le_of_lt hgt) hle1
    rw [heq, Real.cos_pi] at hcos; linarith
  exact Real.sin_pos_of_pos_of_lt_pi (by linarith) (lt_of_le_of_ne (Real.arccos_le_pi c) hne)

lemma slerpVec_zero_and_one {d : ℕ} (a b : Fin d → ℝ)
    (hnotopp : vecNorm a < (1 : ℝ) / 10 ^ 12 ∨ vecNorm b < (1 : ℝ) / 10 ^ 12 ∨
      -1 < vecDot a b / (vecNorm a * vecNorm b)) :
    slerpVec a b 0 = a ∧ slerpVec a b 1 = b := by
  have hlerp : ∀ t : ℝ, (t = 0 ∨ t = 1) → lerpVec a b t = if t = 0 then a else b := by
    rintro _ (rfl | rfl)
    · rw [if_pos rfl]; funext i; unfold lerpVec; ring
    · rw [if_neg (by norm_num)]; funext i; unfold lerpVec; ring
  have hcase : ∀ t : ℝ, (t = 0 ∨ t = 1) → slerpVec a b t = if t = 0 then a else b := by
    intro t ht
    unfold slerpVec; dsimp only
    by_cases hdeg : vecNorm a < (1 : ℝ) / 10 ^ 12 ∨ vecNorm b < (1 : ℝ) / 10 ^ 12
    · rw [if_pos hdeg]; exact hlerp t ht
    · rw [if_neg hdeg]
      set ω := Real.arccos (clampUnit (vecDot a b / (vecNorm a * vecNorm b)))
      by_cases hpar : |ω| < (1 : ℝ) / 10 ^ 6
      · rw [if_pos hpar]; exact hlerp t ht
      · rw [if_neg hpar]
        have hgt : -1 < vecDot a b / (vecNorm a * vecNorm b) := by
          rcases hnotopp with h | h | h
          · exact absurd (Or.inl h) hdeg
          · exact absurd (Or.inr h) hdeg
          · exact h
        obtain ⟨hc1, hc2⟩ := clampUnit_gt_neg_one hgt
        have hsin : Real.sin ω ≠ 0 := ne_of_gt (slerp_sin_pos hc1 hc2 (not_lt.mp hpar))
        rcases ht with rfl | rfl
        · rw [if_pos rfl]; funext i
          simp only [sub_zero, one_mul, zero_mul, Real.sin_zero, zero_div, div_self hsin]; ring
        · rw [if_neg (by norm_num)]; funext i
          simp only [sub_self, zero_mul, one_mul, Real.sin_zero, zero_div, div_self hsin]; ring
  exact ⟨by have h := hcase 0 (Or.inl rfl); rwa [if_pos rfl] at h,
    by have h := hcase 1 (Or.inr rfl); rwa [if_neg one_ne_zero] at h⟩

lemma slerp_trig_normSq (ω t : ℝ) (hsin : Real.sin ω ≠ 0) :
    (Real.sin ((1 - t) * ω) / Real.sin ω) ^ 2 +
      2 * (Real.sin ((1 - t) * ω) / Real.sin ω) *
        (Real.sin (t * ω) / Real.sin ω) * Real.cos ω +
      (Real.sin (t * ω) / Real.sin ω) ^ 2 = 1 := by
  set u := (1 - t) * ω; set v := t * ω
  have hω : ω = u + v := by dsimp only [u, v]; ring
  have hs : Real.sin ω = Real.sin u * Real.cos v + Real.cos u * Real.sin v := by
    conv_lhs => rw [hω]
    exact Real.sin_add u v
  have hc : Real.cos ω = Real.cos u * Real.cos v - Real.sin u * Real.sin v := by
    conv_lhs => rw [hω]
    exact Real.cos_add u v
  have hnum : Real.sin u ^ 2 + 2 * Real.sin u * Real.sin v * Real.cos ω +
      Real.sin v ^ 2 = Real.sin ω ^ 2 := by
    rw [hc, hs]
    have h1 := Real.sin_sq_add_cos_sq u; have h2 := Real.sin_sq_add_cos_sq v
    calc Real.sin u ^ 2 + 2 * Real.sin u * Real.sin v *
           (Real.cos u * Real.cos v - Real.sin u * Real.sin v) + Real.sin v ^ 2
        = Real.sin u ^ 2 * (Real.sin v ^ 2 + Real.cos v ^ 2) +
          2 * Real.sin u * Real.sin v * (Real.cos u * Real.cos v - Real.sin u * Real.sin v) +
          Real.sin v ^ 2 * (Real.sin u ^ 2 + Real.cos u ^ 2) := by rw [h1, h2]; ring
      _ = (Real.sin u * Real.cos v + Real.cos u * Real.sin v) ^ 2 := by ring
  calc (Real.sin u / Real.sin ω) ^ 2 +
         2 * (Real.sin u / Real.sin ω) * (Real.sin v / Real.sin ω) * Real.cos ω +
         (Real.sin v / Real.sin ω) ^ 2
      = (Real.sin u ^ 2 + 2 * Real.sin u * Real.sin v * Real.cos ω +
         Real.sin v ^ 2) / Real.sin ω ^ 2 := by field_simp
    _ = Real.sin ω ^ 2 / Real.sin ω ^ 2 := by rw [hnum]
    _ = 1 := div_self (pow_ne_zero 2 hsin)

/-! ## 3–4. Score ranking, magnitude, structured, and Wanda definitions and lemmas -/

def scoreLt {n : ℕ} (s : Fin n → ℝ) (j i : Fin n) : Prop :=
  s j < s i ∨ (s j = s i ∧ j.val < i.val)

noncomputable def scoreRank {n : ℕ} (s : Fin n → ℝ) (i : Fin n) : ℕ :=
  (Finset.univ.filter (fun j : Fin n => scoreLt s j i)).card

noncomputable def pruneCount (n : ℕ) (s : ℝ) : ℕ := Nat.floor (s * (n : ℝ))
noncomputable def pruneByRank {n : ℕ} (v : Fin n → ℝ) (k : ℕ) : Fin n → ℝ :=
  fun i => if scoreRank (fun x => |v x|) i < k then 0 else v i
noncomputable def pruneThresholdLt {n : ℕ} (v : Fin n → ℝ) (limit : ℝ) : Fin n → ℝ :=
  fun i => if |v i| < limit then 0 else v i
noncomputable def unstructuredMaskGt {n : ℕ} (s : Fin n → ℝ) (limit : ℝ) : Fin n → ℝ :=
  fun i => if s i > limit then 1 else 0
noncomputable def effectivePruneFraction (targetRatio sparsity : ℝ) : ℝ :=
  if sparsity > 0 then sparsity else targetRatio

lemma nat_floor_natCast (n : ℕ) : Nat.floor (n : ℝ) = n := by
  have h1 : Nat.floor (n : ℝ) ≤ n := Nat.cast_le.mp (Nat.floor_le (Nat.cast_nonneg n))
  have h2 : n < Nat.floor (n : ℝ) + 1 := by exact_mod_cast Nat.lt_floor_add_one (n : ℝ)
  omega

lemma scoreLt_irrefl {n : ℕ} (s : Fin n → ℝ) (i : Fin n) : ¬ scoreLt s i i := by
  rintro (h | ⟨_, h⟩) <;> exact lt_irrefl _ h

lemma scoreLt_trans {n : ℕ} (s : Fin n → ℝ) {a b c : Fin n}
    (h1 : scoreLt s a b) (h2 : scoreLt s b c) : scoreLt s a c := by
  rcases h1 with h1 | ⟨e1, h1⟩ <;> rcases h2 with h2 | ⟨e2, h2⟩
  · exact Or.inl (lt_trans h1 h2)
  · exact Or.inl (by rw [← e2]; exact h1)
  · exact Or.inl (by rw [e1]; exact h2)
  · exact Or.inr ⟨e1.trans e2, lt_trans h1 h2⟩

lemma scoreLt_trichotomous {n : ℕ} (s : Fin n → ℝ) (a b : Fin n) :
    scoreLt s a b ∨ a = b ∨ scoreLt s b a := by
  rcases lt_trichotomy (s a) (s b) with h | h | h
  · exact Or.inl (Or.inl h)
  · rcases lt_trichotomy a.val b.val with h' | h' | h'
    · exact Or.inl (Or.inr ⟨h, h'⟩)
    · exact Or.inr (Or.inl (Fin.ext h'))
    · exact Or.inr (Or.inr (Or.inr ⟨h.symm, h'⟩))
  · exact Or.inr (Or.inr (Or.inl h))

lemma scoreRank_lt {n : ℕ} (s : Fin n → ℝ) (i : Fin n) : scoreRank s i < n := by
  unfold scoreRank
  have hss : Finset.univ.filter (fun j : Fin n => scoreLt s j i) ⊂ Finset.univ := by
    rw [Finset.ssubset_iff_subset_ne]
    refine ⟨Finset.filter_subset _ _, fun heq => ?_⟩
    have hm : i ∈ Finset.univ.filter (fun j : Fin n => scoreLt s j i) := by
      rw [heq]; exact Finset.mem_univ i
    exact scoreLt_irrefl s i (Finset.mem_filter.mp hm).2
  have hc := Finset.card_lt_card hss
  rwa [Finset.card_univ, Fintype.card_fin] at hc

lemma scoreRank_strictMono {n : ℕ} (s : Fin n → ℝ) {j i : Fin n}
    (h : scoreLt s j i) : scoreRank s j < scoreRank s i := by
  unfold scoreRank
  apply Finset.card_lt_card
  rw [Finset.ssubset_iff_subset_ne]
  refine ⟨fun x hx => Finset.mem_filter.mpr
    ⟨Finset.mem_univ x, scoreLt_trans s (Finset.mem_filter.mp hx).2 h⟩, fun heq => ?_⟩
  have hm : j ∈ Finset.univ.filter (fun x : Fin n => scoreLt s x j) := by
    rw [heq]; exact Finset.mem_filter.mpr ⟨Finset.mem_univ j, h⟩
  exact scoreLt_irrefl s j (Finset.mem_filter.mp hm).2

lemma scoreRank_injective {n : ℕ} (s : Fin n → ℝ) : Function.Injective (scoreRank s) := by
  intro a b hab
  rcases scoreLt_trichotomous s a b with h | h | h
  · exact absurd hab (ne_of_lt (scoreRank_strictMono s h))
  · exact h
  · exact absurd hab.symm (ne_of_lt (scoreRank_strictMono s h))

lemma card_scoreRank_lt {n : ℕ} (s : Fin n → ℝ) (k : ℕ) (hk : k ≤ n) :
    (Finset.univ.filter (fun i : Fin n => scoreRank s i < k)).card = k := by
  have himg : Finset.univ.image (scoreRank s) = Finset.range n := by
    apply Finset.eq_of_subset_of_card_le
    · intro r hr; rcases Finset.mem_image.mp hr with ⟨i, _, rfl⟩
      exact Finset.mem_range.mpr (scoreRank_lt s i)
    · rw [Finset.card_image_of_injective _ (scoreRank_injective s),
        Finset.card_univ, Fintype.card_fin, Finset.card_range]
  set S := Finset.univ.filter (fun i : Fin n => scoreRank s i < k)
  have hSimg : S.image (scoreRank s) = Finset.range k := by
    ext r
    simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_range, S]
    refine ⟨fun ⟨_, hi, hr⟩ => hr ▸ hi, fun hr => ?_⟩
    have hrn : r ∈ Finset.univ.image (scoreRank s) := by
      rw [himg]; exact Finset.mem_range.mpr (lt_of_lt_of_le hr hk)
    rcases Finset.mem_image.mp hrn with ⟨i, _, hi⟩
    exact ⟨i, by rw [hi]; exact hr, hi⟩
  rw [← Finset.card_image_of_injective S (scoreRank_injective s), hSimg, Finset.card_range]

lemma score_le_of_rank_lt {n : ℕ} (s : Fin n → ℝ) {i j : Fin n}
    (h : scoreRank s i < scoreRank s j) : s i ≤ s j := by
  rcases scoreLt_trichotomous s i j with (h1 | ⟨h1, _⟩) | rfl | hgt
  · exact le_of_lt h1
  · exact le_of_eq h1
  · exact le_refl _
  · exact absurd (lt_trans h (scoreRank_strictMono s hgt)) (lt_irrefl _)

lemma zero_card_pruneByRank {n : ℕ} (v : Fin n → ℝ) (k : ℕ) (hk : k ≤ n) :
    (Finset.univ.filter (fun i : Fin n => pruneByRank v k i = 0)).card =
      max k (Finset.univ.filter (fun i : Fin n => v i = 0)).card := by
  set Z := Finset.univ.filter (fun i : Fin n => v i = 0)
  have hz : Z.card ≤ n := by
    calc Z.card ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
      _ = n := by rw [Finset.card_univ, Fintype.card_fin]
  have hZeq : Z = Finset.univ.filter (fun i : Fin n =>
      scoreRank (fun x => |v x|) i < Z.card) := by
    apply Finset.eq_of_subset_of_card_le
    · intro i hi
      have hvi : v i = 0 := (Finset.mem_filter.mp hi).2
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ i, ?_⟩
      unfold scoreRank
      apply Finset.card_lt_card
      rw [Finset.ssubset_iff_subset_ne]
      refine ⟨fun j hj => ?_, fun heq => ?_⟩
      · have hvj : v j = 0 := by
          rcases (Finset.mem_filter.mp hj).2 with h | ⟨h, _⟩
          · dsimp only at h; rw [hvi, abs_zero] at h; linarith [abs_nonneg (v j)]
          · dsimp only at h; rw [hvi, abs_zero] at h; exact abs_eq_zero.mp h
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ j, hvj⟩
      · have hm : i ∈ Finset.univ.filter (fun j : Fin n =>
            scoreLt (fun x => |v x|) j i) := by rw [heq]; exact hi
        exact scoreLt_irrefl (fun x => |v x|) i (Finset.mem_filter.mp hm).2
    · exact le_of_eq (card_scoreRank_lt (fun x => |v x|) Z.card hz)
  have hset : Finset.univ.filter (fun i : Fin n => pruneByRank v k i = 0) =
      Finset.univ.filter (fun i : Fin n => scoreRank (fun x => |v x|) i < max k Z.card) := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, pruneByRank, lt_max_iff]
    have hiZ : v i = 0 ↔ scoreRank (fun x => |v x|) i < Z.card := by
      have h := Finset.ext_iff.mp hZeq i
      simp only [Z, Finset.mem_filter, Finset.mem_univ, true_and] at h; exact h
    by_cases hlt : scoreRank (fun x => |v x|) i < k
    · rw [if_pos hlt]; exact ⟨fun _ => Or.inl hlt, fun _ => rfl⟩
    · rw [if_neg hlt, hiZ]; exact ⟨Or.inr, fun h => h.resolve_left hlt⟩
  rw [hset, card_scoreRank_lt (fun x => |v x|) (max k Z.card) (max_le hk hz)]

inductive CliPruneMethod | magnitude | structured | depth | width | wanda | sparseGpt
  deriving DecidableEq

def cliPruneAccepted : CliPruneMethod → Bool
  | .magnitude | .depth => true
  | .structured | .width | .wanda | .sparseGpt => false

def rowScore {r c : ℕ} (S : Fin r → Fin c → ℝ) (i : Fin r) : ℝ := ∑ j : Fin c, S i j
def colScore {r c : ℕ} (S : Fin r → Fin c → ℝ) (j : Fin c) : ℝ := ∑ i : Fin r, S i j
noncomputable def rowMask {r c : ℕ} (S : Fin r → Fin c → ℝ) (k : ℕ) : Fin r → Fin c → ℝ :=
  fun i _ => if scoreRank (rowScore S) i < k then 0 else 1
noncomputable def colMask {r c : ℕ} (S : Fin r → Fin c → ℝ) (k : ℕ) : Fin r → Fin c → ℝ :=
  fun _ j => if scoreRank (colScore S) j < k then 0 else 1
def wandaSpecScore (w xNorm : ℝ) : ℝ := |w| * xNorm
noncomputable def wandaCodeScore (w xNorm eps : ℝ) : ℝ :=
  |w| * Real.sqrt (if xNorm ≤ 0 then eps else xNorm)

/-! ## 5–6. Depth pruning and tensor-key preservation definitions and lemmas -/

def validLayerRemoval (present R : Finset ℕ) : Prop :=
  R.Nonempty ∧ R ⊆ present ∧ ∃ l ∈ present, l ∉ R

def newLayerIndex (R : Finset ℕ) (l : ℕ) : ℕ := l - (R.filter (· < l)).card

lemma newLayerIndex_eq_kept_card (R : Finset ℕ) (l : ℕ) :
    newLayerIndex R l = ((Finset.range l).filter (· ∉ R)).card := by
  unfold newLayerIndex
  have hfilter : R.filter (· < l) = (Finset.range l).filter (· ∈ R) := by
    ext x; simp only [Finset.mem_filter, Finset.mem_range, and_comm]
  have hsum : ((Finset.range l).filter (· ∈ R)).card +
      ((Finset.range l).filter (· ∉ R)).card = (Finset.range l).card :=
    Finset.card_filter_add_card_filter_not (· ∈ R)
  rw [Finset.card_range] at hsum; rw [hfilter]; omega

lemma newLayerIndex_strictMono (R : Finset ℕ) {l₁ l₂ : ℕ}
    (hlt : l₁ < l₂) (h1 : l₁ ∉ R) : newLayerIndex R l₁ < newLayerIndex R l₂ := by
  rw [newLayerIndex_eq_kept_card, newLayerIndex_eq_kept_card]
  apply Finset.card_lt_card
  rw [Finset.ssubset_iff_subset_ne]
  refine ⟨fun x hx => ?_, fun heq => ?_⟩
  · rcases Finset.mem_filter.mp hx with ⟨hxlt, hxr⟩
    exact Finset.mem_filter.mpr
      ⟨Finset.mem_range.mpr (lt_trans (Finset.mem_range.mp hxlt) hlt), hxr⟩
  · have hm : l₁ ∈ (Finset.range l₁).filter (· ∉ R) := by
      rw [heq]; exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hlt, h1⟩
    exact lt_irrefl l₁ (Finset.mem_range.mp (Finset.mem_filter.mp hm).1)

lemma kept_card_eq (n : ℕ) (R : Finset ℕ) (hR : R ⊆ Finset.range n) :
    ((Finset.range n).filter (· ∉ R)).card = n - R.card := by
  rw [← newLayerIndex_eq_kept_card]; unfold newLayerIndex
  have hf : R.filter (· < n) = R := by
    ext x; simp only [Finset.mem_filter, and_iff_left_iff_imp]
    intro hx; exact Finset.mem_range.mp (hR hx)
  rw [hf]

inductive TensorKey (α : Type*) | nonLayer (name : α) | layerTensor (tag : α) (layer : ℕ)
  deriving DecidableEq

def mapTensors {α β γ : Type*} (f : α → β → γ) (ts : List (α × β)) : List (α × γ) :=
  ts.map fun p => (p.1, f p.1 p.2)

def depthPruneKey {α : Type*} (R : Finset ℕ) : TensorKey α → Option (TensorKey α)
  | .nonLayer name => some (.nonLayer name)
  | .layerTensor tag l => if l ∈ R then none else some (.layerTensor tag (newLayerIndex R l))

def depthPruneTensors {α β : Type*} (R : Finset ℕ) (ts : List (TensorKey α × β)) :
    List (TensorKey α × β) :=
  ts.filterMap fun p => (depthPruneKey R p.1).map fun k' => (k', p.2)

lemma perm_count_eq {α : Type*} [DecidableEq α] {l₁ l₂ : List α}
    (h : l₁.Perm l₂) (k : α) : l₁.count k = l₂.count k := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.count_cons, ih]
  | swap _ _ _ => simp only [List.count_cons]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

lemma nodup_count_eq {α : Type*} [DecidableEq α] :
    ∀ {l : List α}, l.Nodup → ∀ k : α, l.count k = if k ∈ l then 1 else 0
  | [], _, _ => by simp
  | a :: t, h, k => by
    rw [List.nodup_cons] at h
    have ih := nodup_count_eq h.2 k
    by_cases hka : k = a
    · subst hka
      have h0 : t.count k = 0 := by rw [ih, if_neg h.1]
      simp [h0]
    · have hc : (a :: t).count k = t.count k := by
        simp only [List.count_cons, beq_iff_eq]
        split
        · next heq => cases heq; exact absurd rfl hka
        · exact Nat.add_zero _
      rw [hc, ih]; simp [hka]

lemma depthPruneKey_inj {α : Type*} (R : Finset ℕ) (k₁ k₂ k' : TensorKey α)
    (h1 : depthPruneKey R k₁ = some k') (h2 : depthPruneKey R k₂ = some k') : k₁ = k₂ := by
  cases k₁ with
  | nonLayer _ =>
    cases k₂ with
    | nonLayer _ => simp only [depthPruneKey] at h1 h2; cases h1; cases h2; rfl
    | layerTensor _ l₂ =>
      simp only [depthPruneKey] at h1 h2
      by_cases hl2 : l₂ ∈ R
      · rw [if_pos hl2] at h2; cases h2
      · rw [if_neg hl2] at h2; cases h1; cases h2
  | layerTensor _ l₁ =>
    cases k₂ with
    | nonLayer _ =>
      simp only [depthPruneKey] at h1 h2
      by_cases hl1 : l₁ ∈ R
      · rw [if_pos hl1] at h1; cases h1
      · rw [if_neg hl1] at h1; cases h1; cases h2
    | layerTensor _ l₂ =>
      simp only [depthPruneKey] at h1 h2
      by_cases hl1 : l₁ ∈ R
      · rw [if_pos hl1] at h1; cases h1
      · rw [if_neg hl1] at h1
        by_cases hl2 : l₂ ∈ R
        · rw [if_pos hl2] at h2; cases h2
        · rw [if_neg hl2] at h2; cases h1
          rcases TensorKey.layerTensor.inj (Option.some.inj h2) with ⟨htag, hidx⟩
          subst htag; congr 1
          rcases lt_trichotomy l₁ l₂ with hlt | heq | hgt
          · exact absurd hidx.symm (ne_of_lt (newLayerIndex_strictMono R hlt hl1))
          · exact heq
          · exact absurd hidx (ne_of_lt (newLayerIndex_strictMono R hgt hl2))

lemma filterMap_nodup_of_inj {α β : Type*} (f : α → Option β)
    (hinj : ∀ a₁ a₂ b, f a₁ = some b → f a₂ = some b → a₁ = a₂) :
    ∀ {l : List α}, l.Nodup → (l.filterMap f).Nodup
  | [], _ => List.nodup_nil
  | a :: t, h => by
    rw [List.nodup_cons] at h
    have ih := filterMap_nodup_of_inj f hinj h.2
    cases hfa : f a with
    | none => simp only [List.filterMap_cons, hfa]; exact ih
    | some b =>
      simp only [List.filterMap_cons, hfa, List.nodup_cons]
      refine ⟨fun hb => ?_, ih⟩
      rcases List.mem_filterMap.mp hb with ⟨a', ha', hfa'⟩
      rw [← hinj a a' b hfa hfa'] at ha'; exact h.1 ha'

lemma depthPruneTensors_keys {α β : Type*} (R : Finset ℕ) :
    ∀ (ts : List (TensorKey α × β)),
      (depthPruneTensors R ts).map Prod.fst = (ts.map Prod.fst).filterMap (depthPruneKey R)
  | [] => rfl
  | p :: t => by
    have ih := depthPruneTensors_keys R t
    unfold depthPruneTensors at ih ⊢
    cases hk : depthPruneKey R p.1 with
    | none => simp only [List.filterMap_cons, List.map_cons, hk, Option.map_none, ih]
    | some k' => simp only [List.filterMap_cons, List.map_cons, hk, Option.map_some, ih]

end ProvableContracts.Models
