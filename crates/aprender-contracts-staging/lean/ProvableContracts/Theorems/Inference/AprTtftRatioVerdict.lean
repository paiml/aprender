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
  live cryptographic SHA-256 hashing, live `Session` callback instrumentation, and OS process
  exit propagation are validated by the Rust test suites in `aprender-test-lib`,
  `aprender-serve`, and `apr-cli`.
- Floating-point rounding in `f64` percentile interpolation is modeled over exact `ℝ`.
-/

namespace ProvableContracts.Theorems.Inference.AprTtftRatioVerdict

inductive TtftOutcome where | green | red | notMeasured deriving DecidableEq

def exitCode : TtftOutcome → Nat | .green => 0 | .red => 1 | .notMeasured => 2

/-- CLI exit code delegates directly to the library verdict exit code. -/
def cliExitCode (v : TtftOutcome) : Nat := exitCode v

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

/-- Provenance and anti-vacuity record required by `the_receipt_names_what_was_measured`. -/
structure Provenance where
  hasGgufSha256 : Bool
  hasComparatorPin : Bool
  hasSubjectCommit : Bool
  hasSubjectSha256 : Bool
  hasIntervalMethod : Bool
  nReplicates : Nat
  bandReplicates : Nat
  noDuplicateHost : Bool
  runIdMatches : Bool
  buildMatches : Bool

def provenanceValid (p : Provenance) : Bool :=
  p.hasGgufSha256 && p.hasComparatorPin && p.hasSubjectCommit && p.hasSubjectSha256 &&
  p.hasIntervalMethod && (p.nReplicates == p.bandReplicates) &&
  p.noDuplicateHost && p.runIdMatches && p.buildMatches

def evidenceGate (hostPresent hasMinReps hasRatio hasLcb : Bool) (prov : Provenance)
    (countable : Bool) (raw : TtftOutcome) : TtftOutcome :=
  if hostPresent && hasMinReps && hasRatio && hasLcb && provenanceValid prov && countable then raw
  else .notMeasured

structure PhaseDurations where
  loadMs : ℝ
  promptMs : ℝ
  firstTokenMs : ℝ
  predictedMs : ℝ

def phasesFromMarks (t0 t1 t2 t3 t4 : ℝ) : PhaseDurations :=
  { loadMs := t1 - t0, promptMs := t2 - t1, firstTokenMs := t3 - t2, predictedMs := t4 - t2 }

/-- Server TTFT decomposes into `load_ms + prompt_ms + first_token_ms`. -/
def serverTtft (p : PhaseDurations) : ℝ := p.loadMs + p.promptMs + p.firstTokenMs

/-- Checked duration between two optional marks: missing or out-of-order marks yield `none`,
    never `some 0`. -/
noncomputable def checkedMarkDelta (startMark endMark : Option ℝ) : Option ℝ :=
  match startMark, endMark with
  | some a, some b => if a ≤ b then some (b - a) else none
  | _, _ => none

/-- Two-call checkpoint prefill event timeline built from non-negative segment durations. -/
structure PrefillTimeline where
  t0 : ℝ
  dReserve : ℝ
  dGapBeforePrefill : ℝ
  dGapBeforeFwd1 : ℝ
  dFwd1 : ℝ
  dBetweenFwds : ℝ
  dFwd2 : ℝ
  dGapAfterFwd2 : ℝ
  dToFirstToken : ℝ
  dToDecodeFwd : ℝ
  hReserve : 0 ≤ dReserve
  hGapBeforePrefill : 0 ≤ dGapBeforePrefill
  hGapBeforeFwd1 : 0 ≤ dGapBeforeFwd1
  hFwd1 : 0 ≤ dFwd1
  hBetweenFwds : 0 ≤ dBetweenFwds
  hFwd2 : 0 ≤ dFwd2
  hGapAfterFwd2 : 0 ≤ dGapAfterFwd2
  hToFirstToken : 0 ≤ dToFirstToken
  hToDecodeFwd : 0 ≤ dToDecodeFwd

def PrefillTimeline.reserveEnd (tl : PrefillTimeline) : ℝ := tl.t0 + tl.dReserve
def PrefillTimeline.prefillStarted (tl : PrefillTimeline) : ℝ := tl.reserveEnd + tl.dGapBeforePrefill
def PrefillTimeline.fwd1Start (tl : PrefillTimeline) : ℝ := tl.prefillStarted + tl.dGapBeforeFwd1
def PrefillTimeline.fwd1End (tl : PrefillTimeline) : ℝ := tl.fwd1Start + tl.dFwd1
def PrefillTimeline.fwd2Start (tl : PrefillTimeline) : ℝ := tl.fwd1End + tl.dBetweenFwds
def PrefillTimeline.fwd2End (tl : PrefillTimeline) : ℝ := tl.fwd2Start + tl.dFwd2
def PrefillTimeline.prefillEnded (tl : PrefillTimeline) : ℝ := tl.fwd2End + tl.dGapAfterFwd2
def PrefillTimeline.onTokenStart (tl : PrefillTimeline) : ℝ := tl.prefillEnded + tl.dToFirstToken
def PrefillTimeline.decodeStart (tl : PrefillTimeline) : ℝ := tl.prefillEnded + tl.dToDecodeFwd

structure GapParts where
  load : ℝ
  prefill : ℝ
  firstToken : ℝ
  transfer : ℝ

def gapTtft (g : GapParts) : ℝ := g.load + g.prefill + g.firstToken + g.transfer
def gapOutsidePrefill (g : GapParts) : ℝ := gapTtft g - g.prefill
def p50Lerp (a b t : ℝ) : ℝ := a + t * (b - a)

/-- Sample record for gap-part aggregation: timed-out samples and absent parts are excluded. -/
structure GapSample where
  timedOut : Bool
  partVal : Option ℝ

def completedPartValues : List GapSample → List ℝ
  | [] => []
  | s :: xs =>
    if s.timedOut then completedPartValues xs
    else match s.partVal with
      | some v => v :: completedPartValues xs
      | none => completedPartValues xs

/-- Report a part summary: empty completed set prints as absent (`none`), never `some 0`. -/
def reportPartOrAbsent (vals : List ℝ) (summary : ℝ) : Option ℝ :=
  if vals.isEmpty then none else some summary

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
    shortfall, missing ratio/interval, invalid provenance (including missing hashes/method,
    `n ≠ band.replicates`, duplicate host, run-ID mismatch, or build mismatch), or uncountable
    band exits `2`, and `.notMeasured` absorbs `.red` and `.green`. -/
theorem ttftv_missing_evidence_not_measured
    (hHost hReps hRatio hLcb hCnt : Bool) (prov : Provenance) (raw other : TtftOutcome) :
    ((hHost = false ∨ hReps = false ∨ hRatio = false ∨ hLcb = false ∨
        prov.hasGgufSha256 = false ∨ prov.hasComparatorPin = false ∨
        prov.hasSubjectCommit = false ∨ prov.hasSubjectSha256 = false ∨
        prov.hasIntervalMethod = false ∨ prov.nReplicates ≠ prov.bandReplicates ∨
        prov.noDuplicateHost = false ∨ prov.runIdMatches = false ∨
        prov.buildMatches = false ∨ hCnt = false) →
      exitCode (evidenceGate hHost hReps hRatio hLcb prov hCnt raw) = 2) ∧
    combineOutcome .notMeasured other = .notMeasured ∧
    combineOutcome other .notMeasured = .notMeasured := by
  refine ⟨?_, rfl, by cases other <;> rfl⟩
  intro hmiss; unfold evidenceGate provenanceValid
  rcases hmiss with h | h | h | h | h | h | h | h | h | h | h | h | h | h
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [beq_eq_false_iff_ne.mpr h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]
  · simp [h, exitCode]

/-- `APR-TTFT-INV-004` (`a_band_counts_only_when_both_sides_were_measured`): exact
    biconditional characterizing countable bands, and any uncountable band forces exit `2`
    through `evidenceGate`. -/
theorem ttftv_countable_band_rules
    (st comp : BandStatus) (e be : Nat)
    (hHost hReps hRatio hLcb : Bool) (prov : Provenance) (raw : TtftOutcome) :
    (bandCountable st comp e be = true ↔
      comp = .measured ∧ (st = .measured ∨ st = .nonconformantValid) ∧ e = 0 ∧ be = 0) ∧
    (bandCountable st comp e be = false →
      exitCode (evidenceGate hHost hReps hRatio hLcb prov (bandCountable st comp e be) raw) = 2) := by
  refine ⟨?_, ?_⟩
  · unfold bandCountable; cases st <;> cases comp <;> simp
  · intro hfalse; unfold evidenceGate; simp [hfalse, exitCode]

/-- `APR-TTFT-INV-005`: CLI exit code equals library verdict exit code on `{0, 1, 2}`,
    `exitCode` is injective, and `NOT MEASURED` (exit `2`) is disjoint from `apr` error
    codes (`≥ 3`). -/
theorem ttftv_cli_exit_code_bijection (a b : TtftOutcome) (aprErrCode : Nat)
    (hErr : 3 ≤ aprErrCode) :
    (cliExitCode a = exitCode a) ∧
    (cliExitCode a = 0 ∨ cliExitCode a = 1 ∨ cliExitCode a = 2) ∧
    (exitCode a = exitCode b → a = b) ∧
    exitCode .green = 0 ∧ exitCode .red = 1 ∧ exitCode .notMeasured = 2 ∧
    cliExitCode .notMeasured ≠ aprErrCode := by
  refine ⟨rfl, ?_, fun h => ?_, rfl, rfl, rfl, ?_⟩
  · cases a <;> simp [cliExitCode, exitCode]
  · cases a <;> cases b <;> simp [exitCode] at h ⊢
  · simp [cliExitCode, exitCode]; omega

/-- `APR-TTFT-INV-006` (`the_ttft_splits_by_phase`): `serverTtft = load_ms + prompt_ms + first_token_ms = t3 - t0`,
    `predictedMs = t4 - t2`, missing or out-of-order marks yield `none` (never `some 0`), and
    planting `+Δ` into any single phase moves only that phase's duration by `+Δ`. -/
theorem ttftv_planted_delay_moves_only_own_phase
    (t0 t1 t2 t3 t4 Δ a b : ℝ) :
    let base := phasesFromMarks t0 t1 t2 t3 t4
    (serverTtft base = t3 - t0 ∧ base.predictedMs = t4 - t2) ∧
    (checkedMarkDelta none (some b) = none ∧ checkedMarkDelta (some a) none = none ∧
      (b < a → checkedMarkDelta (some a) (some b) = none)) ∧
    (phasesFromMarks t0 (t1 + Δ) (t2 + Δ) (t3 + Δ) (t4 + Δ) =
      { base with loadMs := base.loadMs + Δ }) ∧
    (phasesFromMarks t0 t1 (t2 + Δ) (t3 + Δ) (t4 + Δ) =
      { base with promptMs := base.promptMs + Δ }) ∧
    (phasesFromMarks t0 t1 t2 (t3 + Δ) t4 =
      { base with firstTokenMs := base.firstTokenMs + Δ }) ∧
    (phasesFromMarks t0 t1 t2 t3 (t4 + Δ) =
      { base with predictedMs := base.predictedMs + Δ }) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold serverTtft phasesFromMarks; exact ⟨by ring, rfl⟩
  · refine ⟨rfl, rfl, fun hlt => ?_⟩
    simp only [checkedMarkDelta, if_neg (not_le.mpr hlt)]
  · unfold phasesFromMarks; congr 1 <;> ring
  · unfold phasesFromMarks; congr 1 <;> ring
  · unfold phasesFromMarks; congr 1; ring
  · unfold phasesFromMarks; congr 1; ring

/-- `APR-TTFT-INV-007`: for any two-call checkpoint `PrefillTimeline`, both prompt forwards
    `[fwd1Start, fwd1End]` and `[fwd2Start, fwd2End]` are bracketed inside
    `[prefillStarted, prefillEnded]`, `reserveEnd ≤ prefillStarted`,
    `prefillEnded ≤ onTokenStart`, `prefillEnded ≤ decodeStart`, and `promptMs` bounds the
    combined duration of both prompt forwards. -/
theorem ttftv_prefill_marks_bracket_prompt_forwards (tl : PrefillTimeline) :
    (tl.prefillStarted ≤ tl.fwd1Start ∧ tl.fwd1Start ≤ tl.fwd1End ∧ tl.fwd1End ≤ tl.prefillEnded) ∧
    (tl.prefillStarted ≤ tl.fwd2Start ∧ tl.fwd2Start ≤ tl.fwd2End ∧ tl.fwd2End ≤ tl.prefillEnded) ∧
    tl.reserveEnd ≤ tl.prefillStarted ∧
    tl.prefillEnded ≤ tl.onTokenStart ∧
    tl.prefillEnded ≤ tl.decodeStart ∧
    (tl.fwd1End - tl.fwd1Start) + (tl.fwd2End - tl.fwd2Start) ≤
      (phasesFromMarks tl.t0 tl.prefillStarted tl.prefillEnded tl.onTokenStart tl.decodeStart).promptMs := by
  simp only [PrefillTimeline.reserveEnd, PrefillTimeline.prefillStarted,
    PrefillTimeline.fwd1Start, PrefillTimeline.fwd1End,
    PrefillTimeline.fwd2Start, PrefillTimeline.fwd2End,
    PrefillTimeline.prefillEnded, PrefillTimeline.onTokenStart,
    PrefillTimeline.decodeStart, phasesFromMarks]
  have h1 := tl.hGapBeforePrefill
  have h2 := tl.hGapBeforeFwd1
  have h3 := tl.hFwd1
  have h4 := tl.hBetweenFwds
  have h5 := tl.hFwd2
  have h6 := tl.hGapAfterFwd2
  have h7 := tl.hToFirstToken
  have h8 := tl.hToDecodeFwd
  refine ⟨⟨by linarith, by linarith, by linarith⟩,
    ⟨by linarith, by linarith, by linarith⟩,
    by linarith, by linarith, by linarith, by linarith⟩

/-- `APR-TTFT-INV-008` (`the_gap_is_read_by_phase`): planting `+Δ` into any part shifts only
    that part and `gapTtft` by `+Δ` (leaving the other 3 parts unchanged), shifts
    `gapOutsidePrefill` by `+Δ` iff the shifted part is not `prefill`, shifts `p50Lerp`
    equivariantly by `+Δ`, excludes timed-out samples, prints absent parts as `none` (never
    `some 0`), and preserves `verdictOfReceipt` with or without phase keys. -/
theorem ttftv_gap_reader_planted_delay_and_outcome_invariance
    (g : GapParts) (r : ReceiptSummary) (s : GapSample) (xs : List GapSample)
    (Δ floor a b t summary : ℝ) :
    let gLoad := { g with load := g.load + Δ }
    let gPrefill := { g with prefill := g.prefill + Δ }
    let gFirst := { g with firstToken := g.firstToken + Δ }
    let gTransfer := { g with transfer := g.transfer + Δ }
    (gLoad.load = g.load + Δ ∧ gLoad.prefill = g.prefill ∧ gLoad.firstToken = g.firstToken ∧
     gLoad.transfer = g.transfer ∧ gapTtft gLoad = gapTtft g + Δ ∧
     gapOutsidePrefill gLoad = gapOutsidePrefill g + Δ) ∧
    (gPrefill.load = g.load ∧ gPrefill.prefill = g.prefill + Δ ∧ gPrefill.firstToken = g.firstToken ∧
     gPrefill.transfer = g.transfer ∧ gapTtft gPrefill = gapTtft g + Δ ∧
     gapOutsidePrefill gPrefill = gapOutsidePrefill g) ∧
    (gFirst.load = g.load ∧ gFirst.prefill = g.prefill ∧ gFirst.firstToken = g.firstToken + Δ ∧
     gFirst.transfer = g.transfer ∧ gapTtft gFirst = gapTtft g + Δ ∧
     gapOutsidePrefill gFirst = gapOutsidePrefill g + Δ) ∧
    (gTransfer.load = g.load ∧ gTransfer.prefill = g.prefill ∧ gTransfer.firstToken = g.firstToken ∧
     gTransfer.transfer = g.transfer + Δ ∧ gapTtft gTransfer = gapTtft g + Δ ∧
     gapOutsidePrefill gTransfer = gapOutsidePrefill g + Δ) ∧
    p50Lerp (a + Δ) (b + Δ) t = p50Lerp a b t + Δ ∧
    (s.timedOut = true → completedPartValues (s :: xs) = completedPartValues xs) ∧
    reportPartOrAbsent [] summary = none ∧
    verdictOfReceipt floor { r with phases := some g } =
      verdictOfReceipt floor { r with phases := none } := by
  unfold gapOutsidePrefill gapTtft p50Lerp verdictOfReceipt reportPartOrAbsent
  refine ⟨⟨rfl, rfl, rfl, rfl, by ring, by ring⟩,
    ⟨rfl, rfl, rfl, rfl, by ring, by ring⟩,
    ⟨rfl, rfl, rfl, rfl, by ring, by ring⟩,
    ⟨rfl, rfl, rfl, rfl, by ring, by ring⟩,
    by ring, fun hto => ?_, rfl, rfl⟩
  simp [completedPartValues, hto]

end ProvableContracts.Theorems.Inference.AprTtftRatioVerdict
