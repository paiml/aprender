/-!
# CRUX-E-07: Latency P50/P95/P99 Nearest-Rank Percentiles (`crux-E-07-v1`)
Pure Lean 4 formalization of `compute_percentile` and `compute_percentile_ladder`
in `crates/aprender-core/src/metrics/percentile.rs`.

## Not Proved
- CLI argument parsing (`apr bench --percentiles`, `CE08FD8-INV-005`, exempt via
  `crates/apr-cli/tests/falsification_crux_e_07.rs::falsify_crux_e_07_help_mentions_default_50_95_99`),
  JSON formatting (`latency_p<N>_ms`), live model-load benchmarking (`FALSIFY-CRUX-E-07-006`,
  blocked on absent GGUF fixture), and the fact that `crates/apr-cli/src/commands/bench.rs:536-545`
  loops over `compute_percentile` directly (mapping non-`Ok` to `null`) rather than calling
  `compute_percentile_ladder`.
- IEEE-754 `f64` rounding/casting in `(percentile / 100.0 * n).ceil() as usize`, non-integer and
  non-finite `f64` percentiles, and in-place `f64` `sort_by` are abstracted to exact integer
  nearest-rank arithmetic over sorted `List Nat`.
-/
namespace ProvableContracts.Theorems.Inference.CruxE07LatencyPercentiles
def nearestRankIdx (p n : Nat) : Nat := min (((p * n + 99) / 100) - 1) (n - 1)
theorem nearestRankIdx_lt (p n : Nat) (hn : n > 0) : nearestRankIdx p n < n := by
  unfold nearestRankIdx; omega
def IsSorted (xs : List Nat) : Prop :=
  ∀ (i j : Nat) (hi : i < xs.length) (hj : j < xs.length), i ≤ j → xs[i]'hi ≤ xs[j]'hj
/-- CE08FD8-INV-001: Nearest-rank percentile is monotone non-decreasing in `p` (`P50 ≤ P95 ≤ P99`). -/
theorem ce07_percentile_monotone_in_rank (xs : List Nat) (hxs : xs.length > 0)
    (hsort : IsSorted xs) {p1 p2 : Nat} (hp : p1 ≤ p2) :
    xs[nearestRankIdx p1 xs.length]'(nearestRankIdx_lt p1 xs.length hxs) ≤
    xs[nearestRankIdx p2 xs.length]'(nearestRankIdx_lt p2 xs.length hxs) := by
  apply hsort; unfold nearestRankIdx
  have hmul := Nat.add_le_add_right (Nat.mul_le_mul_right xs.length hp) 99
  have hdiv := Nat.div_le_div_right (c := 100) hmul; omega
/-- CE08FD8-INV-002: Strictly positive samples yield strictly positive percentiles belonging to `xs`. -/
theorem ce07_percentile_strictly_positive (xs : List Nat) (hxs : xs.length > 0)
    (hpos : ∀ x ∈ xs, x > 0) (p : Nat) :
    xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs) > 0 ∧
    xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs) ∈ xs :=
  ⟨hpos _ (List.getElem_mem _), List.getElem_mem _⟩
inductive SampleVal where | finite (v : Int) | nonFinite deriving DecidableEq
inductive PercentileOutcome where
  | ok (v : Nat) | emptySamples | invalidPercentile | nonFiniteSample | negativeSample
  deriving DecidableEq
def scanSamples : List SampleVal → Option PercentileOutcome
  | [] => none | .nonFinite :: _ => some .nonFiniteSample
  | .finite v :: rest => if v < 0 then some .negativeSample else scanSamples rest
def validatePercentile (samples : List SampleVal) (p : Nat) (okVal : Nat) : PercentileOutcome :=
  if samples.isEmpty then .emptySamples else if p = 0 || p > 100 then .invalidPercentile
  else match scanSamples samples with | some err => err | none => .ok okVal
private theorem scanSamples_nonFinite (samples : List SampleVal)
    (hnf : SampleVal.nonFinite ∈ samples) (hnn : ∀ v, SampleVal.finite v ∈ samples → 0 ≤ v) :
    scanSamples samples = some .nonFiniteSample := by
  induction samples with
  | nil => simp at hnf
  | cons a rest ih => cases a with
    | nonFinite => rfl
    | finite v =>
      have hv : ¬(v < 0) := by have := hnn v (by simp); omega
      simp [scanSamples, hv, ih ((List.mem_cons.mp hnf).resolve_left (by simp)) (fun w hw => hnn w (List.mem_cons_of_mem _ hw))]
private theorem scanSamples_negative (samples : List SampleVal)
    (hfin : SampleVal.nonFinite ∉ samples) (hneg : ∃ v, SampleVal.finite v ∈ samples ∧ v < 0) :
    scanSamples samples = some .negativeSample := by
  induction samples with
  | nil => rcases hneg with ⟨_, h, _⟩; simp at h
  | cons a rest ih => cases a with
    | nonFinite => exact absurd (List.mem_cons_self ..) hfin
    | finite v =>
      by_cases hv : v < 0
      · simp [scanSamples, hv]
      · simp only [scanSamples, hv, ↓reduceIte]; apply ih (fun h => hfin (List.mem_cons_of_mem _ h))
        rcases hneg with ⟨w, hw, hwlt⟩; rcases List.mem_cons.mp hw with h | h
        · injection h with hEq; subst hEq; exact absurd hwlt hv
        · exact ⟨w, h, hwlt⟩
private theorem scanSamples_valid (samples : List SampleVal)
    (hfin : SampleVal.nonFinite ∉ samples) (hnn : ∀ v, SampleVal.finite v ∈ samples → 0 ≤ v) :
    scanSamples samples = none := by
  induction samples with
  | nil => rfl
  | cons a rest ih => cases a with
    | nonFinite => exact absurd (List.mem_cons_self ..) hfin
    | finite v =>
      have hv : ¬(v < 0) := by have := hnn v (List.mem_cons_self ..); omega
      simp [scanSamples, hv, ih (fun h => hfin (List.mem_cons_of_mem _ h)) (fun w hw => hnn w (List.mem_cons_of_mem _ hw))]
/-- CE08FD8-INV-003: Four pairwise-distinct failure variants, never `.ok` (all 10 disequalities). -/
theorem ce07_ill_formed_distinct_outcomes (samples : List SampleVal) (p okVal : Nat) :
    validatePercentile [] p okVal = .emptySamples ∧
    (samples ≠ [] → (p = 0 ∨ p > 100) → validatePercentile samples p okVal = .invalidPercentile) ∧
    (0 < p → p ≤ 100 → SampleVal.nonFinite ∈ samples →
      (∀ v, SampleVal.finite v ∈ samples → 0 ≤ v) → validatePercentile samples p okVal = .nonFiniteSample) ∧
    (0 < p → p ≤ 100 → SampleVal.nonFinite ∉ samples →
      (∃ v, SampleVal.finite v ∈ samples ∧ v < 0) → validatePercentile samples p okVal = .negativeSample) ∧
    PercentileOutcome.emptySamples ≠ .invalidPercentile ∧ PercentileOutcome.emptySamples ≠ .nonFiniteSample ∧
    PercentileOutcome.emptySamples ≠ .negativeSample ∧ PercentileOutcome.invalidPercentile ≠ .nonFiniteSample ∧
    PercentileOutcome.invalidPercentile ≠ .negativeSample ∧ PercentileOutcome.nonFiniteSample ≠ .negativeSample ∧
    PercentileOutcome.emptySamples ≠ .ok okVal ∧ PercentileOutcome.invalidPercentile ≠ .ok okVal ∧
    PercentileOutcome.nonFiniteSample ≠ .ok okVal ∧ PercentileOutcome.negativeSample ≠ .ok okVal := by
  refine ⟨rfl, ?_, ?_, ?_, by decide, by decide, by decide, by decide, by decide, by decide,
    by simp, by simp, by simp, by simp⟩
  · intro hne hp; cases samples with
    | nil => exact absurd rfl hne
    | cons _ _ =>
      rcases hp with rfl | hgt
      · simp [validatePercentile]
      · have hgt' : decide (p > 100) = true := by simp [hgt]
        simp [validatePercentile, hgt']
  · intro hp0 hp100 hnf hnn
    have hne : samples.isEmpty = false := by cases samples <;> simp at hnf ⊢
    unfold validatePercentile; simp [hne, scanSamples_nonFinite samples hnf hnn]; omega
  · intro hp0 hp100 hfin hneg
    have hne : samples.isEmpty = false := by
      cases samples with | nil => rcases hneg with ⟨_, h, _⟩; simp at h | cons _ _ => rfl
    unfold validatePercentile; simp [hne, scanSamples_negative samples hfin hneg]; omega
/-- CE08FD8-INV-004: Nearest-rank `p = 100` selects index `n - 1` (`max(xs)` on sorted non-empty `xs`). -/
theorem ce07_p100_equals_max (xs : List Nat) (hxs : xs.length > 0)
    (hsort : IsSorted xs) (i : Nat) (hi : i < xs.length) :
    nearestRankIdx 100 xs.length = xs.length - 1 ∧
    xs[i]'hi ≤ xs[nearestRankIdx 100 xs.length]'(nearestRankIdx_lt 100 xs.length hxs) := by
  have hidx : nearestRankIdx 100 xs.length = xs.length - 1 := by
    unfold nearestRankIdx; have hdiv : (100 * xs.length + 99) / 100 = xs.length := by omega
    rw [hdiv]; omega
  exact ⟨hidx, hsort i _ hi _ (by omega)⟩
def pointsStrictlyAscending : List Nat → Bool
  | [] | [_] => true | a :: b :: rest => decide (a < b) && pointsStrictlyAscending (b :: rest)
def listMonotone : List Nat → Bool
  | [] | [_] => true | a :: b :: rest => decide (a ≤ b) && listMonotone (b :: rest)
inductive PercentileLadderOutcome where
  | ok (vals : List Nat) | pointsNotSorted | subFailure (err : PercentileOutcome) | monotonicityViolated
  deriving DecidableEq
def evalLadderPoints (samples : List SampleVal) (xs : List Nat) (hxs : xs.length > 0) :
    List Nat → Except PercentileOutcome (List Nat)
  | [] => .ok []
  | p :: ps =>
    match validatePercentile samples p (xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs)) with
    | .ok v => (evalLadderPoints samples xs hxs ps).map (v :: ·)
    | err => .error err
def computePercentileLadder (samples : List SampleVal) (xs : List Nat) (hxs : xs.length > 0)
    (pts : List Nat) : PercentileLadderOutcome :=
  if !pointsStrictlyAscending pts then .pointsNotSorted
  else match evalLadderPoints samples xs hxs pts with
    | .error err => .subFailure err
    | .ok vals => if listMonotone vals then .ok vals else .monotonicityViolated
private theorem pointsStrictlyAscending_sorted (pts : List Nat) (h : pointsStrictlyAscending pts = true) : IsSorted pts := by
  induction pts with
  | nil => intro i _ hi; simp at hi
  | cons a rest ih => cases rest with
    | nil => intro i j hi hj _; simp at hi hj; cases i <;> cases j <;> simp_all
    | cons b bs =>
      simp only [pointsStrictlyAscending, Bool.and_eq_true, decide_eq_true_eq] at h
      have htail := ih h.2; intro i j hi hj hij; cases i with
      | zero => cases j with
        | zero => exact Nat.le_refl _
        | succ j' => simpa using Nat.le_trans (Nat.le_of_lt h.1) (htail 0 j' (by simp) (by simpa using hj) (Nat.zero_le _))
      | succ i' => cases j with
        | zero => omega
        | succ j' => exact htail i' j' (by simpa using hi) (by simpa using hj) (Nat.le_of_succ_le_succ hij)
private theorem listMonotone_of_isSorted (vs : List Nat) (h : IsSorted vs) : listMonotone vs = true := by
  induction vs with
  | nil => rfl
  | cons a rest ih => cases rest with | nil => rfl | cons b bs =>
      simp only [listMonotone, Bool.and_eq_true, decide_eq_true_eq]
      exact ⟨h 0 1 (by simp) (by simp) (by omega), ih (fun i j hi hj hij =>
        h (i + 1) (j + 1) (by simpa using hi) (by simpa using hj) (Nat.add_le_add_right hij 1))⟩
private theorem evalLadderPoints_ok (samples : List SampleVal) (xs : List Nat) (hxs : xs.length > 0) (pts : List Nat)
    (hne : samples ≠ []) (hfin : SampleVal.nonFinite ∉ samples) (hnn : ∀ v, SampleVal.finite v ∈ samples → 0 ≤ v)
    (hpts : ∀ p ∈ pts, 0 < p ∧ p ≤ 100) :
    evalLadderPoints samples xs hxs pts =
      .ok (pts.map fun p => xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs)) := by
  have hne' : samples.isEmpty = false := by cases samples <;> simp_all
  have hscan := scanSamples_valid samples hfin hnn
  induction pts with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨hp0, hp100⟩ := hpts p (List.mem_cons_self ..)
    have hbad : (p = 0 || p > 100) = false := by simp [show ¬(p = 0) by omega, show ¬(p > 100) by omega]
    have hval : validatePercentile samples p (xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs)) =
        .ok (xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs)) := by
      unfold validatePercentile; simp [hne', hbad, hscan]
    simp [evalLadderPoints, hval, ih (fun q hq => hpts q (List.mem_cons_of_mem _ hq)), Except.map]
/-- `percentile_ladder`: models `compute_percentile_ladder` (`PointsNotSorted`, `SubFailure`,
    `MonotonicityViolated` -> `Ok`), proving unsorted points return `.pointsNotSorted`, empty samples
    return `.subFailure .emptySamples`, and valid ascending ladders (including `[50, 95, 99]`) return
    `.ok` with a monotone non-decreasing output ladder. -/
theorem ce07_percentile_ladder_sound (samples : List SampleVal) (xs pts : List Nat) (hxs : xs.length > 0) :
    (pointsStrictlyAscending pts = false → computePercentileLadder samples xs hxs pts = .pointsNotSorted) ∧
    (pointsStrictlyAscending pts = true → samples = [] → pts ≠ [] →
      computePercentileLadder samples xs hxs pts = .subFailure .emptySamples) ∧
    (pointsStrictlyAscending pts = true → samples ≠ [] → SampleVal.nonFinite ∉ samples →
      (∀ v, SampleVal.finite v ∈ samples → 0 ≤ v) → (∀ p ∈ pts, 0 < p ∧ p ≤ 100) → IsSorted xs →
      computePercentileLadder samples xs hxs pts =
        .ok (pts.map fun p => xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs)) ∧
      IsSorted (pts.map fun p => xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs))) ∧
    pointsStrictlyAscending [50, 95, 99] = true ∧
    ([50, 95, 99].all fun p => decide (0 < p && p ≤ 100)) = true := by
  refine ⟨fun hns => by simp [computePercentileLadder, hns], fun has hnil hpts => ?_,
    fun has hne hfin hnn hrange hsort => ?_, by decide, by decide⟩
  · cases pts with | nil => exact absurd rfl hpts | cons p ps =>
      simp [computePercentileLadder, has, hnil, evalLadderPoints, validatePercentile]
  · have hmono : IsSorted (pts.map fun p => xs[nearestRankIdx p xs.length]'(nearestRankIdx_lt p xs.length hxs)) := by
      intro i j hi hj hij; simp only [List.length_map] at hi hj; simp only [List.getElem_map]
      exact ce07_percentile_monotone_in_rank xs hxs hsort (pointsStrictlyAscending_sorted pts has i j hi hj hij)
    rw [computePercentileLadder, has, evalLadderPoints_ok samples xs hxs pts hne hfin hnn hrange]
    simp [listMonotone_of_isSorted _ hmono, hmono]
end ProvableContracts.Theorems.Inference.CruxE07LatencyPercentiles
