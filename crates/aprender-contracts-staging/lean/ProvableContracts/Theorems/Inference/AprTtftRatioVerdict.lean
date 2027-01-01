import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# TTFT Ratio Verdict & Phase-Split Invariants (`contracts/apr-ttft-ratio-verdict-v1.yaml`)

Models `crates/aprender-test-lib/src/perf_gate/ttft_verdict.rs`,
`crates/aprender-serve/src/api/mod_create_demo.rs` (`PhaseTimings`), and
`crates/aprender-serve/src/session.rs` (`Turn.prefill_started/ended`) for
`APR-TTFT-INV-001`..`APR-TTFT-INV-008` and all 5 contract equations.

## Not Proved
- YAML/JSON parsing (`scripts/perf-matrix.yaml`, `v1-provenance.json`, `receipt.r<N>.json`),
  SHA-256 run-ID re-derivation, live `Session` callback instrumentation, and OS process exit
  status propagation are validated by the Rust test suites in `aprender-test-lib`,
  `aprender-serve`, and `apr-cli`.
- Floating-point rounding in `f64` percentile interpolation is modeled over exact `ℝ`.
-/

namespace ProvableContracts.Theorems.Inference.AprTtftRatioVerdict

inductive TtftOutcome where | green | red | notMeasured deriving DecidableEq
def exitCode : TtftOutcome → Nat | .green => 0 | .red => 1 | .notMeasured => 2
inductive BandStatus where
  | measured | nonconformantValid | invalidCorrectness | comparatorStale | unmeasured | na
  deriving DecidableEq
def combineOutcome (a b : TtftOutcome) : TtftOutcome :=
  match a, b with
  | .notMeasured, _ | _, .notMeasured => .notMeasured
  | .red, _ | _, .red => .red
  | .green, .green => .green
noncomputable def floorVerdict (floor minLcb : ℝ) : TtftOutcome :=
  if floor ≤ minLcb then .green else .red
noncomputable def hostMin (x : ℝ) (xs : List ℝ) : ℝ := xs.foldl min x
def bandCountable (status compStatus : BandStatus) (errors baseErrors : Nat) : Bool :=
  (compStatus == .measured) &&
  (status == .measured || status == .nonconformantValid) &&
  (errors == 0) && (baseErrors == 0)
def evidenceGate (hostPresent hasMinReps hasRatio hasLcb hasProv countable : Bool)
    (raw : TtftOutcome) : TtftOutcome :=
  if hostPresent && hasMinReps && hasRatio && hasLcb && hasProv && countable then raw
  else .notMeasured
structure PhaseDurations where
  loadMs : ℝ
  promptMs : ℝ
  firstTokenMs : ℝ
  predictedMs : ℝ
def phasesFromMarks (t0 t1 t2 t3 t4 : ℝ) : PhaseDurations :=
  { loadMs := t1 - t0, promptMs := t2 - t1, firstTokenMs := t3 - t2, predictedMs := t4 - t2 }
structure GapParts where
  load : ℝ
  prefill : ℝ
  firstToken : ℝ
  transfer : ℝ
def gapTtft (g : GapParts) : ℝ := g.load + g.prefill + g.firstToken + g.transfer
def gapOutsidePrefill (g : GapParts) : ℝ := gapTtft g - g.prefill
def p50Lerp (a b t : ℝ) : ℝ := a + t * (b - a)
structure ReceiptSummary where
  minLcb : ℝ
  phases : Option GapParts
noncomputable def verdictOfReceipt (floor : ℝ) (r : ReceiptSummary) : TtftOutcome :=
  floorVerdict floor r.minLcb

private lemma hostMin_le_and_mem (xs : List ℝ) :
    ∀ x, (∀ y ∈ x :: xs, hostMin x xs ≤ y) ∧ hostMin x xs ∈ x :: xs := by
  induction xs with
  | nil => intro x; simp [hostMin]
  | cons z zs ih =>
    intro x
    have h := ih (min x z)
    have hfold : hostMin x (z :: zs) = hostMin (min x z) zs := rfl
    rw [hfold]
    refine ⟨fun y hy => ?_, ?_⟩
    · rcases List.mem_cons.mp hy with hyx | hy'
      · rw [hyx]; exact le_trans (h.1 (min x z) List.mem_cons_self) (min_le_left x z)
      · rcases List.mem_cons.mp hy' with hyz | hy''
        · rw [hyz]; exact le_trans (h.1 (min x z) List.mem_cons_self) (min_le_right x z)
        · exact h.1 y (List.mem_cons_of_mem _ hy'')
    · rcases List.mem_cons.mp h.2 with heq | hmem
      · rw [heq]
        rcases min_cases x z with ⟨hmin, _⟩ | ⟨hmin, _⟩
        · rw [hmin]; exact List.mem_cons_self
        · rw [hmin]; exact List.mem_cons_of_mem x List.mem_cons_self
      · exact List.mem_cons_of_mem x (List.mem_cons_of_mem z hmem)

/-- `APR-TTFT-INV-001` (`ttft_ratio_meets_the_floor`): inclusive matrix floor decides
    GREEN (`≥ floor`) vs RED (`< floor`), parametric in `floor`. -/
theorem ttftv_floor_from_matrix (floor minLcb : ℝ) :
    (floorVerdict floor minLcb = .green ↔ floor ≤ minLcb) ∧
    (floorVerdict floor minLcb = .red ↔ minLcb < floor) ∧
    floorVerdict (1 / 2) (49 / 100) = .red ∧
    floorVerdict (1 / 2) (50 / 100) = .green ∧
    floorVerdict (3 / 10) (49 / 100) = .green := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold floorVerdict; split_ifs with h <;> simp [h]
  · unfold floorVerdict; split_ifs with h
    · exact ⟨(fun hc => by cases hc), fun hlt => absurd hlt (not_lt.mpr h)⟩
    · exact ⟨fun _ => lt_of_not_ge h, fun _ => rfl⟩
  · unfold floorVerdict; rw [if_neg (by norm_num)]
  · unfold floorVerdict; rw [if_pos (by norm_num)]
  · unfold floorVerdict; rw [if_pos (by norm_num)]

/-- `APR-TTFT-INV-002`: `hostMin` attains the true minimum over replicates (so any single
    replicate `< floor` forces RED), illustrated by `(1.2, 1.2, 1.2, 1.2, 0.4)`. -/
theorem ttftv_host_figure_is_min (floor x : ℝ) (xs : List ℝ) :
    ((∀ y ∈ x :: xs, hostMin x xs ≤ y) ∧ hostMin x xs ∈ x :: xs) ∧
    ((∃ y ∈ x :: xs, y < floor) → floorVerdict floor (hostMin x xs) = .red) ∧
    (hostMin (12 / 10) [12 / 10, 12 / 10, 12 / 10, 4 / 10] = 4 / 10 ∧
      floorVerdict (1 / 2) (hostMin (12 / 10) [12 / 10, 12 / 10, 12 / 10, 4 / 10]) = .red) := by
  have hm : hostMin (12 / 10) [12 / 10, 12 / 10, 12 / 10, 4 / 10] = 4 / 10 := by
    unfold hostMin; simp only [List.foldl_cons, List.foldl_nil, min_self]
    rw [min_eq_right (by norm_num)]
  refine ⟨hostMin_le_and_mem xs x, ?_, hm, ?_⟩
  · rintro ⟨y, hy, hlt⟩
    have hle := (hostMin_le_and_mem xs x).1 y hy
    unfold floorVerdict; rw [if_neg (not_le.mpr (lt_of_le_of_lt hle hlt))]
  · rw [hm]; unfold floorVerdict; rw [if_neg (by norm_num)]

/-- `APR-TTFT-INV-003` (`the_receipt_names_what_was_measured`): any missing host, replicate
    shortfall, missing ratio/interval, or missing provenance exits `2`, and `.notMeasured`
    absorbs `.red` and `.green`. -/
theorem ttftv_missing_evidence_not_measured
    (hHost hReps hRatio hLcb hProv hCnt : Bool) (raw other : TtftOutcome) :
    ((hHost = false ∨ hReps = false ∨ hRatio = false ∨ hLcb = false ∨ hProv = false) →
      exitCode (evidenceGate hHost hReps hRatio hLcb hProv hCnt raw) = 2) ∧
    combineOutcome .notMeasured other = .notMeasured ∧
    combineOutcome other .notMeasured = .notMeasured := by
  refine ⟨?_, rfl, by cases other <;> rfl⟩
  intro hmiss; unfold evidenceGate
  rcases hmiss with h | h | h | h | h <;> simp [h, exitCode]

/-- `APR-TTFT-INV-004` (`a_band_counts_only_when_both_sides_were_measured`): exact
    biconditional characterizing countable bands. -/
theorem ttftv_countable_band_rules (st comp : BandStatus) (e be : Nat) :
    bandCountable st comp e be = true ↔
      comp = .measured ∧ (st = .measured ∨ st = .nonconformantValid) ∧ e = 0 ∧ be = 0 := by
  unfold bandCountable; cases st <;> cases comp <;> simp

/-- `APR-TTFT-INV-005`: `exitCode` is injective on `{green ↦ 0, red ↦ 1, notMeasured ↦ 2}`. -/
theorem ttftv_cli_exit_code_bijection (a b : TtftOutcome) :
    (exitCode a = exitCode b → a = b) ∧
    exitCode .green = 0 ∧ exitCode .red = 1 ∧ exitCode .notMeasured = 2 := by
  refine ⟨fun h => ?_, rfl, rfl, rfl⟩
  cases a <;> cases b <;> simp [exitCode] at h ⊢

/-- `APR-TTFT-INV-006` (`the_ttft_splits_by_phase`): planting `+Δ` into any single phase
    moves only that phase's duration by `+Δ` and leaves the other three unchanged. -/
theorem ttftv_planted_delay_moves_only_own_phase (t0 t1 t2 t3 t4 Δ : ℝ) :
    let base := phasesFromMarks t0 t1 t2 t3 t4
    (phasesFromMarks t0 (t1 + Δ) (t2 + Δ) (t3 + Δ) (t4 + Δ) =
      { base with loadMs := base.loadMs + Δ }) ∧
    (phasesFromMarks t0 t1 (t2 + Δ) (t3 + Δ) (t4 + Δ) =
      { base with promptMs := base.promptMs + Δ }) ∧
    (phasesFromMarks t0 t1 t2 (t3 + Δ) t4 =
      { base with firstTokenMs := base.firstTokenMs + Δ }) ∧
    (phasesFromMarks t0 t1 t2 t3 (t4 + Δ) =
      { base with predictedMs := base.predictedMs + Δ }) := by
  unfold phasesFromMarks; refine ⟨?_, ?_, ?_, ?_⟩ <;> congr 1 <;> ring

/-- `APR-TTFT-INV-007`: two-call checkpoint prefill `[s1, e1], [s2, e2]` lies inside
    `[pStart, pEnd]` with `reserveEnd ≤ pStart`, `pEnd ≤ onTokenStart`, `pEnd ≤ decStart`. -/
theorem ttftv_prefill_marks_bracket_prompt_forwards
    (reserveEnd pStart s1 e1 s2 e2 pEnd onTokenStart decStart : ℝ)
    (hRes : reserveEnd ≤ pStart) (h1 : pStart ≤ s1 ∧ s1 ≤ e1 ∧ e1 ≤ s2)
    (h2 : s2 ≤ e2 ∧ e2 ≤ pEnd) (hTok : pEnd ≤ onTokenStart) (hDec : pEnd ≤ decStart) :
    (pStart ≤ s1 ∧ e1 ≤ pEnd) ∧ (pStart ≤ s2 ∧ e2 ≤ pEnd) ∧
    reserveEnd ≤ s1 ∧ e2 ≤ onTokenStart ∧ e2 ≤ decStart := by
  exact ⟨⟨h1.1, by linarith⟩, ⟨by linarith, h2.2⟩, by linarith, by linarith, by linarith⟩

/-- `APR-TTFT-INV-008` (`the_gap_is_read_by_phase`): planting `+Δ` shifts `gapTtft` by `+Δ`,
    shifts `gapOutsidePrefill` by `+Δ` iff the shifted part is not `prefill`, shifts `p50Lerp`
    equivariantly by `+Δ`, and adding/removing phase keys never changes `verdictOfReceipt`. -/
theorem ttftv_gap_reader_planted_delay_and_outcome_invariance
    (g : GapParts) (r : ReceiptSummary) (Δ floor a b t : ℝ) :
    (gapTtft { g with load := g.load + Δ } = gapTtft g + Δ ∧
     gapOutsidePrefill { g with load := g.load + Δ } = gapOutsidePrefill g + Δ) ∧
    (gapTtft { g with prefill := g.prefill + Δ } = gapTtft g + Δ ∧
     gapOutsidePrefill { g with prefill := g.prefill + Δ } = gapOutsidePrefill g) ∧
    (gapTtft { g with firstToken := g.firstToken + Δ } = gapTtft g + Δ ∧
     gapOutsidePrefill { g with firstToken := g.firstToken + Δ } = gapOutsidePrefill g + Δ) ∧
    (gapTtft { g with transfer := g.transfer + Δ } = gapTtft g + Δ ∧
     gapOutsidePrefill { g with transfer := g.transfer + Δ } = gapOutsidePrefill g + Δ) ∧
    p50Lerp (a + Δ) (b + Δ) t = p50Lerp a b t + Δ ∧
    verdictOfReceipt floor { r with phases := some g } =
      verdictOfReceipt floor { r with phases := none } := by
  unfold gapOutsidePrefill gapTtft p50Lerp verdictOfReceipt
  refine ⟨⟨by ring, by ring⟩, ⟨by ring, by ring⟩, ⟨by ring, by ring⟩, ⟨by ring, by ring⟩,
    by ring, rfl⟩

end ProvableContracts.Theorems.Inference.AprTtftRatioVerdict
