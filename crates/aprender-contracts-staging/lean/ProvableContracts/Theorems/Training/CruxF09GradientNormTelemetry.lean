import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Gradient-Norm Telemetry & L2 Clipping Invariants (`contracts/crux-F-09-v1.yaml`)
Models `crates/aprender-core/src/metrics/grad_norm.rs` (`compute_grad_norm_l2` 39–50,
`clip_grad_norm` 69–101, `detect_grad_spike` 128–161, `analyze_history` 179–238).

## Not Proved
- IEEE-754 `f64` rounding/overflow/NaN/±Inf (`GradVal`), in-place `f64` `sort_by` on
  `history[k-window..k]` (abstracted to sorted window `w0 :: ws`), and `detect_grad_spike`'s
  `ratio` field and `assert!` preconditions (`window > 0`, `multiplier > 0`, `k < history.len()`).
- `clip_grad_norm` error variants (`EmptyGradients`, `NonFiniteGradient`, `NonFiniteMaxNorm`,
  `NonPositiveMaxNorm`): `clipVec`/`clipNormPair` operate on finite real vectors (`clipNormPair []
  maxNorm = (0, 0)` vs Rust `ClipOutcome::EmptyGradients` at `grad_norm.rs:78`).
- `HistoryReport` omits empty-history defaults, `num_spikes` aggregation, and
  `clipping_non_expansive` (`+ 1e-9` tolerance in `grad_norm.rs:206-210` vs exact `<=` in YAML).
- CLI `--history-file --json` dispatch, 8-key JSON serialization (`CF0EFDC-INV-005`, exempt via
  `crates/apr-cli/tests/falsification_crux_f_09.rs::falsify_crux_f_09_json_emits_aggregate_keys`),
  and the unimplemented live `--log-grad-norm` hook.
-/
namespace ProvableContracts.Theorems.Training.CruxF09GradientNormTelemetry
inductive GradVal where | finite (x : ℝ) | nonFinite
def sumSq : List ℝ → ℝ | [] => 0 | x :: xs => x * x + sumSq xs
def extractFinite : List GradVal → Option (List ℝ)
  | [] => some [] | .nonFinite :: _ => none | .finite x :: xs => (extractFinite xs).map (x :: ·)
inductive GradNormOutcome where | ok (v : ℝ) | emptyGradients | nonFiniteGradient
noncomputable def computeGradNormL2 (g : List GradVal) : GradNormOutcome :=
  match g with
  | [] => .emptyGradients
  | _ :: _ => match extractFinite g with | none => .nonFiniteGradient | some xs => .ok (Real.sqrt (sumSq xs))
noncomputable def clipVec (g : List ℝ) (maxNorm : ℝ) : List ℝ :=
  let pre := Real.sqrt (sumSq g)
  if pre ≤ maxNorm then g else g.map fun x => (maxNorm / pre) * x
noncomputable def clipNormPair (g : List ℝ) (maxNorm : ℝ) : ℝ × ℝ :=
  (Real.sqrt (sumSq g), Real.sqrt (sumSq (clipVec g maxNorm)))
inductive SpikeOutcome where | notEnoughHistory | noSpike | spike deriving DecidableEq
def windowSlice (history : List ℝ) (k window : Nat) : List ℝ := (history.drop (k - window)).take window
noncomputable def medianOfSorted (w : List ℝ) : ℝ :=
  match h : w.length with
  | 0 => 0
  | _ + 1 =>
    if w.length % 2 = 1 then w[w.length / 2]'(by omega)
    else (w[w.length / 2 - 1]'(by omega) + w[w.length / 2]'(by omega)) / 2
noncomputable def detectGradSpike (k window : Nat) (val median mult : ℝ) : SpikeOutcome :=
  if k < window then .notEnoughHistory else if val > mult * median then .spike else .noSpike
structure StepRecord where
  gradNorm : ℝ
  gradNormClipped : Option ℝ
def listSum : List ℝ → ℝ | [] => 0 | x :: xs => x + listSum xs
def listMin (d : ℝ) : List ℝ → ℝ | [] => d | [x] => x | x :: xs => min x (listMin d xs)
def listMax (d : ℝ) : List ℝ → ℝ | [] => d | [x] => x | x :: xs => max x (listMax d xs)
structure HistoryReport where
  numSteps : Nat
  minVal : ℝ
  maxVal : ℝ
  meanVal : ℝ
  allNonNegative : Bool
  maxExceedsCap : Bool
noncomputable def analyzeHistory (records : List StepRecord) (maxGradNorm : Option ℝ) : HistoryReport :=
  letI := Classical.propDecidable
  let norms := records.map (·.gradNorm)
  { numSteps := records.length, minVal := listMin 0 norms, maxVal := listMax 0 norms
    meanVal := listSum norms / (records.length : ℝ)
    allNonNegative := records.all fun r => decide (0 ≤ r.gradNorm)
    maxExceedsCap := match maxGradNorm with
      | none => false
      | some cap => records.any fun r =>
          match r.gradNormClipped with | none => false | some c => decide (c > cap + (1 : ℝ) / 1000000) }
private lemma sumSq_nonneg (g : List ℝ) : 0 ≤ sumSq g := by
  induction g with | nil => exact le_refl 0 | cons x xs ih => exact add_nonneg (mul_self_nonneg x) ih
private lemma sumSq_map_scale (s : ℝ) (g : List ℝ) : sumSq (g.map fun x => s * x) = s ^ 2 * sumSq g := by
  induction g with | nil => simp [sumSq] | cons x xs ih => simp only [List.map_cons, sumSq, ih]; ring
private lemma post_norm_eq_maxNorm (g : List ℝ) (maxNorm : ℝ)
    (hm : 0 < maxNorm) (hgt : ¬(Real.sqrt (sumSq g) ≤ maxNorm)) : (clipNormPair g maxNorm).2 = maxNorm := by
  have hprePos : 0 < Real.sqrt (sumSq g) := lt_trans hm (lt_of_not_ge hgt)
  unfold clipNormPair clipVec; simp only [hgt, ↓reduceIte, sumSq_map_scale]
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (le_of_lt (div_pos hm hprePos))]
  exact div_mul_cancel₀ maxNorm (ne_of_gt hprePos)
private lemma listMin_le_mem (d x : ℝ) (xs : List ℝ) : ∀ a ∈ x :: xs, listMin d (x :: xs) ≤ a := by
  induction xs generalizing x with
  | nil => intro a ha; simp [listMin] at ha ⊢; rw [ha]
  | cons y ys ih => intro a ha; simp only [listMin]; rcases List.mem_cons.mp ha with rfl | hmem
                    · exact min_le_left _ _
                    · exact le_trans (min_le_right _ _) (ih y a hmem)
private lemma mem_le_listMax (d x : ℝ) (xs : List ℝ) : ∀ a ∈ x :: xs, a ≤ listMax d (x :: xs) := by
  induction xs generalizing x with
  | nil => intro a ha; simp [listMax] at ha ⊢; rw [ha]
  | cons y ys ih => intro a ha; simp only [listMax]; rcases List.mem_cons.mp ha with rfl | hmem
                    · exact le_max_left _ _
                    · exact le_trans (ih y a hmem) (le_max_right _ _)
private lemma le_listMin_of_forall (d x : ℝ) (xs : List ℝ) (b : ℝ) (hb : ∀ a ∈ x :: xs, b ≤ a) : b ≤ listMin d (x :: xs) := by
  induction xs generalizing x with
  | nil => exact hb x (List.mem_cons_self ..)
  | cons y ys ih => exact le_min (hb x (List.mem_cons_self ..)) (ih y (fun a ha => hb a (List.mem_cons_of_mem _ ha)))
private lemma medianOfSorted_bounds (w0 : ℝ) (ws : List ℝ) :
    listMin 0 (w0 :: ws) ≤ medianOfSorted (w0 :: ws) ∧ medianOfSorted (w0 :: ws) ≤ listMax 0 (w0 :: ws) := by
  unfold medianOfSorted; simp only [List.length_cons]
  split_ifs with hodd
  · exact ⟨listMin_le_mem 0 w0 ws _ (List.getElem_mem _), mem_le_listMax 0 w0 ws _ (List.getElem_mem _)⟩
  · have hlen : (w0 :: ws).length = ws.length + 1 := rfl
    have h1 := listMin_le_mem 0 w0 ws _ (List.getElem_mem (n := (ws.length + 1) / 2 - 1) (by omega))
    have h2 := listMin_le_mem 0 w0 ws _ (List.getElem_mem (n := (ws.length + 1) / 2) (by omega))
    have h3 := mem_le_listMax 0 w0 ws _ (List.getElem_mem (n := (ws.length + 1) / 2 - 1) (by omega))
    have h4 := mem_le_listMax 0 w0 ws _ (List.getElem_mem (n := (ws.length + 1) / 2) (by omega))
    exact ⟨by linarith, by linarith⟩
private lemma listMin_sum_max_bounds (d x : ℝ) (xs : List ℝ) :
    ((x :: xs).length : ℝ) * listMin d (x :: xs) ≤ listSum (x :: xs) ∧
    listSum (x :: xs) ≤ ((x :: xs).length : ℝ) * listMax d (x :: xs) := by
  induction xs generalizing x with
  | nil => simp [listMin, listMax, listSum]
  | cons y ys ih =>
    obtain ⟨hmin, hmax⟩ := ih y
    have hlen : ((x :: y :: ys).length : ℝ) = 1 + ((y :: ys).length : ℝ) := by simp; ring
    have hnn : (0 : ℝ) ≤ ((y :: ys).length : ℝ) := by positivity
    simp only [listMin, listMax, listSum, hlen] at hmin hmax ⊢
    exact ⟨by have h1 := min_le_left x (listMin d (y :: ys)); have h2 := min_le_right x (listMin d (y :: ys)); nlinarith,
      by have h1 := le_max_left x (listMax d (y :: ys)); have h2 := le_max_right x (listMax d (y :: ys)); nlinarith⟩
/-- `CF0EFDC-INV-001` (`grad_norm_definition`): empty yields `.emptyGradients`, any non-finite
    entry yields `.nonFiniteGradient`, and any non-empty finite vector yields `0 ≤ v` with `v² = sumSq`. -/
theorem cf09_grad_norm_nonneg_and_empty_distinct (x : ℝ) (xs : List ℝ) (g : List GradVal) :
    computeGradNormL2 [] = .emptyGradients ∧
    (GradVal.nonFinite ∈ g → computeGradNormL2 g = .nonFiniteGradient) ∧
    ∃ v, computeGradNormL2 ((x :: xs).map GradVal.finite) = .ok v ∧ 0 ≤ v ∧ v ^ 2 = sumSq (x :: xs) := by
  have hnf : ∀ l : List GradVal, GradVal.nonFinite ∈ l → extractFinite l = none := by
    intro l; induction l with
    | nil => simp
    | cons a as ih =>
      intro hmem; cases a with
      | nonFinite => rfl
      | finite _ => simp [extractFinite, ih ((List.mem_cons.mp hmem).resolve_left (by simp))]
  have hfin : ∀ l : List ℝ, extractFinite (l.map GradVal.finite) = some l := by
    intro l; induction l with | nil => rfl | cons _ _ ih => simp [extractFinite, ih]
  refine ⟨rfl, fun hmem => ?_, ⟨Real.sqrt (sumSq (x :: xs)), ?_, Real.sqrt_nonneg _, Real.sq_sqrt (sumSq_nonneg _)⟩⟩
  · cases g with | nil => simp at hmem | cons _ _ => simp [computeGradNormL2, hnf _ hmem]
  · simp [computeGradNormL2, extractFinite, hfin]
/-- `CF0EFDC-INV-002`: `clipNormPair` is non-expansive (`post ≤ pre`) for `maxNorm > 0`, and
    whenever `pre ≤ maxNorm`, `clipVec` leaves the gradient vector unchanged (`post = pre`). -/
theorem cf09_clip_non_expansive (g : List ℝ) (maxNorm : ℝ) (hm : 0 < maxNorm) :
    (clipNormPair g maxNorm).2 ≤ (clipNormPair g maxNorm).1 ∧
    (Real.sqrt (sumSq g) ≤ maxNorm → clipVec g maxNorm = g ∧ (clipNormPair g maxNorm).2 = (clipNormPair g maxNorm).1) := by
  by_cases hle : Real.sqrt (sumSq g) ≤ maxNorm
  · unfold clipNormPair clipVec; simp [hle]
  · have hpost := post_norm_eq_maxNorm g maxNorm hm hle
    exact ⟨by rw [hpost]; exact le_of_lt (lt_of_not_ge hle), fun h => absurd h hle⟩
/-- `CF0EFDC-INV-003`: for `maxNorm > 0`, `clipNormPair` enforces `post ≤ maxNorm ≤ maxNorm + 1e-6`. -/
theorem cf09_clip_respects_cap (g : List ℝ) (maxNorm : ℝ) (hm : 0 < maxNorm) :
    (clipNormPair g maxNorm).2 ≤ maxNorm ∧ (clipNormPair g maxNorm).2 ≤ maxNorm + (1 : ℝ) / 1000000 := by
  have hcap : (clipNormPair g maxNorm).2 ≤ maxNorm := by
    by_cases hle : Real.sqrt (sumSq g) ≤ maxNorm
    · unfold clipNormPair clipVec; simp [hle]
    · rw [post_norm_eq_maxNorm g maxNorm hm hle]
  exact ⟨hcap, by linarith⟩
/-- `CF0EFDC-INV-004` (`grad_spike_detection`): rolling-window slice has length `window`, odd/even
    `medianOfSorted` lies in `[min, max]`, `k < window → .notEnoughHistory`, and for `k ≥ window`,
    `.spike ↔ val > mult * median` with threshold dominance above `mult * max` and below `mult * min`. -/
theorem cf09_spike_detection_iff (history : List ℝ) (w0 : ℝ) (ws : List ℝ) (k window : Nat) (val mult : ℝ) :
    (window ≤ k → k ≤ history.length → (windowSlice history k window).length = window) ∧
    (listMin 0 (w0 :: ws) ≤ medianOfSorted (w0 :: ws) ∧ medianOfSorted (w0 :: ws) ≤ listMax 0 (w0 :: ws)) ∧
    (k < window → detectGradSpike k window val (medianOfSorted (w0 :: ws)) mult = .notEnoughHistory) ∧
    (window ≤ k →
      (detectGradSpike k window val (medianOfSorted (w0 :: ws)) mult = .spike ↔ val > mult * medianOfSorted (w0 :: ws)) ∧
      (detectGradSpike k window val (medianOfSorted (w0 :: ws)) mult = .noSpike ↔ val ≤ mult * medianOfSorted (w0 :: ws)) ∧
      (0 ≤ mult → val > mult * listMax 0 (w0 :: ws) → detectGradSpike k window val (medianOfSorted (w0 :: ws)) mult = .spike) ∧
      (0 ≤ mult → val ≤ mult * listMin 0 (w0 :: ws) → detectGradSpike k window val (medianOfSorted (w0 :: ws)) mult = .noSpike)) := by
  obtain ⟨hlo, hhi⟩ := medianOfSorted_bounds w0 ws
  refine ⟨fun hwk hkl => by simp [windowSlice]; omega, ⟨hlo, hhi⟩, fun hlt => by unfold detectGradSpike; simp [hlt], fun hge => ?_⟩
  have hnot : ¬(k < window) := by omega
  unfold detectGradSpike; simp only [hnot, ↓reduceIte]
  refine ⟨by by_cases h : val > mult * medianOfSorted (w0 :: ws) <;> simp [h],
    by by_cases h : val > mult * medianOfSorted (w0 :: ws) <;> simp [h, not_le_of_gt, le_of_not_gt],
    fun hm hgt => if_pos (by nlinarith), fun hm hle => if_neg (by nlinarith)⟩
/-- `grad_history_schema`: `analyzeHistory` computes `numSteps`, `min ≤ mean ≤ max`, `allNonNegative`
    (implying `0 ≤ minVal`), `maxGradNorm = none → maxExceedsCap = false`, and `maxExceedsCap` iff `∃ c > cap + 1e-6`. -/
theorem cf09_history_report_num_steps (r0 : StepRecord) (rs : List StepRecord) (cap : ℝ) :
    let rep := analyzeHistory (r0 :: rs) (some cap)
    rep.numSteps = (r0 :: rs).length ∧ rep.minVal ≤ rep.meanVal ∧ rep.meanVal ≤ rep.maxVal ∧
    (rep.allNonNegative = true ↔ ∀ r ∈ r0 :: rs, 0 ≤ r.gradNorm) ∧ (rep.allNonNegative = true → 0 ≤ rep.minVal) ∧
    (analyzeHistory (r0 :: rs) none).maxExceedsCap = false ∧
    (rep.maxExceedsCap = true ↔ ∃ r ∈ r0 :: rs, ∃ c, r.gradNormClipped = some c ∧ c > cap + (1 : ℝ) / 1000000) := by
  have hlen : (0 : ℝ) < ((r0 :: rs).length : ℝ) := by simp; positivity
  obtain ⟨hmin, hmax⟩ := listMin_sum_max_bounds 0 r0.gradNorm (rs.map (·.gradNorm))
  have hmlen : ((r0.gradNorm :: rs.map (·.gradNorm)).length : ℝ) = ((r0 :: rs).length : ℝ) := by simp
  rw [hmlen] at hmin hmax
  refine ⟨rfl, by simp only [analyzeHistory, List.map_cons]; rw [le_div_iff₀ hlen]; linarith,
    by simp only [analyzeHistory, List.map_cons]; rw [div_le_iff₀ hlen]; linarith, by simp [analyzeHistory], ?_, rfl, ?_⟩
  · intro hall; simp only [analyzeHistory, List.map_cons] at hall ⊢
    have hnn : ∀ r ∈ r0 :: rs, 0 ≤ r.gradNorm := by simpa using hall
    exact le_listMin_of_forall 0 r0.gradNorm (rs.map (·.gradNorm)) 0 (fun a ha => by
      rcases List.mem_cons.mp ha with rfl | hm; exact hnn r0 (List.mem_cons_self ..)
      rcases List.mem_map.mp hm with ⟨r, hr, rfl⟩; exact hnn r (List.mem_cons_of_mem _ hr))
  · simp only [analyzeHistory, List.any_eq_true]; constructor
    · rintro ⟨r, hr, h⟩; cases hc : r.gradNormClipped with
      | none => simp [hc] at h | some c => exact ⟨r, hr, c, hc, by simpa [hc] using h⟩
    · rintro ⟨r, hr, c, hc, hgt⟩; exact ⟨r, hr, by simpa [hc] using hgt⟩
end ProvableContracts.Theorems.Training.CruxF09GradientNormTelemetry
